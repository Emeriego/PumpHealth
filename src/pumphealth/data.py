"""Load the survey data and check incoming tables."""

from pathlib import Path

import pandas as pd

from pumphealth.config import DATA_DIR, LABELS, REQUIRED_COLUMNS, TARGET


class InvalidDataError(ValueError):
    """The table can't be used; the message says why in plain words."""


def find_file(folder: Path, name: str) -> Path:
    """Find a file whatever its capitals (X_train.csv or x_train.csv)."""
    for path in folder.glob("*.csv"):
        if path.name.lower() == name.lower():
            return path
    raise FileNotFoundError(f"{name} not found in {folder}. See data/README.md for how to download the data.")


def load_training_data(folder: Path = DATA_DIR) -> pd.DataFrame:
    """Join features and labels on the pump id and drop rows that repeat another pump exactly."""
    features = pd.read_csv(find_file(folder, "X_train.csv"))
    labels = pd.read_csv(find_file(folder, "y_train.csv"))
    df = features.merge(labels, on="id", validate="one_to_one")
    unknown = set(df[TARGET]) - set(LABELS)
    if unknown:
        raise InvalidDataError(f"Unknown pump status: {sorted(unknown)}")
    return df.drop_duplicates(subset=df.columns.difference(["id"])).reset_index(drop=True)


def check_columns(df: pd.DataFrame) -> None:
    if df.empty:
        raise InvalidDataError("The table has no rows.")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise InvalidDataError(f"Missing columns: {', '.join(missing)}")
