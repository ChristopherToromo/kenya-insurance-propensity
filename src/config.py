"""Project settings: data source, business assumptions and model parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "2024_Finaccess_Publicdata.dta"
PROCESSED_FILE = ROOT / "data" / "processed" / "adults.parquet"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
METRICS_FILE = ROOT / "reports" / "metrics.json"

# Official FinAccess 2024 public microdata (CBK, KNBS, FSD Kenya), Stata format.
# Linked from https://finaccess.knbs.or.ke/reports-and-datasets (hosted on Google Drive).
GDRIVE_FILE_ID = "1FVLHMXH7kbl0hqKVc-ZfluQYN-pp0UZ_"
# Public GitHub copy of the same file, used if Google Drive is unreachable.
MIRROR_ZIP_URL = (
    "https://github.com/ItsjustWanjiru/debt-distress-capstone/raw/main/Data/2024_Finaccess_Publicdata.zip"
)
# SHA-256 of the official file. Any download must match it.
RAW_SHA256 = "fe2d1839b2433f79541942f541c4b83822f525b38d98e50c8b40906974f70a4c"

TARGET = "has_insurance"   # uses any insurance product other than NHIF (the public health fund)
WEIGHT = "weight"          # survey weight: how many Kenyan adults each respondent represents
CLUSTER = "cluster"        # survey cluster (enumeration area)

# Split by survey cluster so neighbours in the same village/estate never sit on both sides.
TRAIN_FRACTION = 0.70
VALID_FRACTION = 0.15

# Business assumptions (illustrative, Kenyan shillings):
# a mobile-money-led micro-insurance campaign using outbound agent calls.
COST_PER_CONTACT_KES = 30.0      # agent time + airtime per call
VALUE_PER_POLICY_KES = 600.0     # first-year margin from one new policy

# Kept for fairness checks but NOT used by the model. Including sex adds ~0.01 ROC-AUC but
# halves the share of women on the contact list, which would entrench the gender gap.
PROTECTED = ["sex"]

RANDOM_STATE = 42

LGBM_PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.02,
    num_leaves=15,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=2.0,
    random_state=RANDOM_STATE,
    verbose=-1,
)
