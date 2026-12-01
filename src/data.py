"""Step 2 - Data acquisition: download, verify and load FinAccess 2024, then split by cluster."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from src import config

# Raw survey column -> clean name. Only these columns are read.
COLUMNS = {
    # identifiers and design
    "A07": "cluster", "indWeight": "weight", "filt": "adult",
    # target
    "Insurance_excluding_NHIF_fnl": "has_insurance",
    # who they are and where they live
    "county": "county", "A08": "urban_rural", "Sex": "sex", "A18": "age",
    "Education": "education", "Marital": "marital", "Quintiles": "wealth_quintile",
    "livelihoodcat": "livelihood", "NHM": "household_size", "ID_card": "has_id",
    "fl_score": "financial_literacy", "experienced_shock": "experienced_shock",
    # phone and digital behaviour
    "S1": "phone_ownership", "S2__2": "has_smartphone", "S3": "internet_frequency",
    "S7_5": "app_skill",
    # other financial products held (not insurance)
    "mobile_money_access": "mobile_money", "Mobile_bank_usage": "mobile_banking",
    "bank_usage1": "commercial_bank", "Sacco_usage": "sacco", "Informal_group_usage": "chama",
    "formal_digital_sav": "formal_digital_savings", "Fuliza_loan": "fuliza",
    "hustler_fund_loan": "hustler_fund", "digital_app_loan": "digital_app_loan",
    "Microfinance_usage_fnl": "microfinance", "NHIF": "nhif", "NSSF": "nssf",
    "Pension_excluding_NSSF": "private_pension", "Investment_usage_fnl": "investments",
}


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> None:
    """Fetch the official Stata file and check its SHA-256 fingerprint."""
    if config.RAW_FILE.exists() and not force:
        return
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
        gdown.download(id=config.GDRIVE_FILE_ID, output=str(config.RAW_FILE), quiet=False)
    except Exception as exc:
        print(f"Google Drive download failed ({exc}); using GitHub copy.")
        with urllib.request.urlopen(config.MIRROR_ZIP_URL, timeout=300) as resp:
            zipfile.ZipFile(io.BytesIO(resp.read())).extract(config.RAW_FILE.name, config.RAW_DIR)
    digest = _sha256(config.RAW_FILE)
    if digest != config.RAW_SHA256:
        config.RAW_FILE.unlink()
        raise ValueError(f"Downloaded file does not match the official FinAccess 2024 file ({digest}).")


def load() -> pd.DataFrame:
    """Adults (18+) with clean column names and a 0/1 target. Cached as parquet."""
    if config.PROCESSED_FILE.exists():
        return pd.read_parquet(config.PROCESSED_FILE)
    import pyreadstat

    download()
    df, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=list(COLUMNS), apply_value_formats=True)
    df = df.rename(columns=COLUMNS)
    df = df[df["adult"] == 1].drop(columns="adult").reset_index(drop=True)
    df[config.TARGET] = (df[config.TARGET] == "Usage").astype(int)
    config.PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_FILE, index=False)
    return df


def cluster_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 split of whole survey clusters, done within each county.

    Respondents in the same cluster share a neighbourhood, so a random row split would
    let the model "see" neighbours of test respondents. Splitting within counties keeps
    every county represented in every set.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    part = {}
    for _, g in df.groupby("county", observed=True):
        clusters = g[config.CLUSTER].unique()
        rng.shuffle(clusters)
        n = len(clusters)
        a = int(round(n * config.TRAIN_FRACTION))
        b = int(round(n * (config.TRAIN_FRACTION + config.VALID_FRACTION)))
        for i, c in enumerate(clusters):
            part[c] = "train" if i < a else "valid" if i < b else "test"
    s = df[config.CLUSTER].map(part)
    return df[s == "train"].copy(), df[s == "valid"].copy(), df[s == "test"].copy()
