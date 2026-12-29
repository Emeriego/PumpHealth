"""Paths, column lists and labels used across the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "pumphealth.joblib"
REPORTS_DIR = ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
APP_ASSETS = ROOT / "app" / "assets"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET = "status_group"
# The position in this list is the class code the model learns. This is the only place it is defined.
LABELS = ["functional", "functional needs repair", "non functional"]

# Raw columns the model needs. Everything else in the survey is an ID, free text or a duplicate of these.
RAW_NUMERIC = ["amount_tsh", "gps_height", "longitude", "latitude", "population", "construction_year"]
LOW_CARDINALITY = [
    "basin",
    "public_meeting",
    "permit",
    "scheme_management",
    "extraction_type",
    "management",
    "payment",
    "water_quality",
    "quantity",
    "source",
    "waterpoint_type",
]
HIGH_CARDINALITY = ["funder", "installer", "lga"]
CATEGORICAL = LOW_CARDINALITY + HIGH_CARDINALITY
REQUIRED_COLUMNS = ["date_recorded", *RAW_NUMERIC, *CATEGORICAL]

# Survey values that mean "we don't know".
PLACEHOLDERS = {"", "0", "unknown", "none", "n/a", "na", "null", "nan"}
MISSING = "missing"
