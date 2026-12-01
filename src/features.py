"""Step 4 - Feature engineering.

Leakage rule: no variable that is built from insurance use is allowed in. FinAccess also
publishes summary variables such as "access strand", "formal prudential" and the financial
health scores; several of these count insurance, so none of them are used.
"""
from __future__ import annotations

import pandas as pd

from src import config

PRODUCTS = [
    "mobile_money", "mobile_banking", "commercial_bank", "sacco", "chama",
    "formal_digital_savings", "fuliza", "hustler_fund", "digital_app_loan",
    "microfinance", "nhif", "nssf", "private_pension", "investments",
]
CATEGORICAL = [
    "county", "urban_rural", "sex", "education", "marital", "wealth_quintile",
    "livelihood", "financial_literacy", "phone_ownership", "internet_frequency", "app_skill",
]
NUMERIC = ["age", "household_size", "has_id", "experienced_shock", "has_smartphone", "products_held"] + PRODUCTS

YES = {"Usage", "Yes", "Has ID (National Identity Card (ID),Passport,Alien ID)", 1, 1.0}

# Long survey answer labels -> short readable ones.
SHORT_LABELS = {
    "phone_ownership": {
        "I own a mobile that only I use/Nina simu ambayo ni mimi tu ninaitumia": "Own phone",
        "I own a mobile phone that both me and others use/Nina simu ya mkononi ambayo mim": "Own, shared",
        "I don’t own a mobile phone but am able to use someone else’s phone regularly": "Borrow phone",
        "I don’t own or use a mobile phone/Sina wala situmii simu ya mkononi": "No phone",
    },
    "internet_frequency": {
        'Daily/"Kila siku"': "Daily", 'Weekly/Kila wiki"': "Weekly", 'Monthly/Mara moja kwa mwezi"': "Monthly",
        'Less ofteN/Mara kwa mara"': "Less often", 'Never/Situmii"': "Never",
    },
}


def _flag(s: pd.Series) -> pd.Series:
    return s.isin(YES).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in PRODUCTS + ["has_id", "experienced_shock"]:
        out[col] = _flag(df[col])
    out["has_smartphone"] = pd.to_numeric(df["has_smartphone"], errors="coerce")
    out["products_held"] = out[PRODUCTS].sum(axis=1)
    out["age"] = pd.to_numeric(df["age"], errors="coerce")
    out["household_size"] = pd.to_numeric(df["household_size"], errors="coerce")
    for col in CATEGORICAL:
        s = df[col].astype("object")
        s = s.replace(SHORT_LABELS.get(col, {}))
        s = s.where(~s.astype(str).str.contains("Refused|Don't Know|DO NOT READ", case=False, na=False))
        out[col] = s.astype("category")
    return out[CATEGORICAL + NUMERIC]


def category_levels(train: pd.DataFrame) -> dict[str, list]:
    return {col: list(train[col].cat.categories) for col in CATEGORICAL}


def align_categories(levels, other: pd.DataFrame) -> pd.DataFrame:
    if isinstance(levels, pd.DataFrame):
        levels = category_levels(levels)
    other = other.copy()
    for col in CATEGORICAL:
        other[col] = pd.Categorical(other[col].astype("object"), categories=levels[col])
    return other
