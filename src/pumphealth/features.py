"""Turn raw survey rows into model features. Row by row, so nothing can leak from the test data."""

import numpy as np
import pandas as pd

from pumphealth.config import CATEGORICAL, MISSING, PLACEHOLDERS

NUMERIC_FEATURES = ["pump_age", "longitude", "latitude", "gps_height", "population_log", "amount_tsh_log"]
MAX_AGE = 100


def _number(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce").astype(float)


def _category(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.lower()
    return text.mask(text.isna() | text.isin(PLACEHOLDERS), MISSING).astype(object)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """The survey writes 0 for unknown years, heights, populations and coordinates; here they become missing values."""
    out = pd.DataFrame(index=df.index)
    recorded = pd.to_datetime(df["date_recorded"], errors="coerce").dt.year.astype(float)
    built = _number(df, "construction_year")
    out["pump_age"] = (recorded - built.where(built > 0)).clip(0, MAX_AGE)

    # Tanzania lies between about 29 and 41 degrees east, so a longitude near 0 means "no GPS reading".
    longitude = _number(df, "longitude")
    has_gps = longitude > 1
    out["longitude"] = longitude.where(has_gps)
    out["latitude"] = _number(df, "latitude").where(has_gps)

    height = _number(df, "gps_height")
    out["gps_height"] = height.where(height != 0)
    population = _number(df, "population")
    out["population_log"] = np.log1p(population.where(population > 0))
    out["amount_tsh_log"] = np.log1p(_number(df, "amount_tsh").clip(lower=0))

    for column in CATEGORICAL:
        out[column] = _category(df[column])
    return out
