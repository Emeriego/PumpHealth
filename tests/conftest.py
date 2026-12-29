import numpy as np
import pandas as pd
import pytest

from pumphealth.config import APP_ASSETS, LABELS, TARGET


@pytest.fixture
def pumps() -> pd.DataFrame:
    """The made-up example pumps that ship with the app."""
    return pd.read_csv(APP_ASSETS / "example_pumps.csv")


@pytest.fixture
def labelled(pumps) -> pd.DataFrame:
    """A larger made-up survey in which dry pumps have always failed, so a model has something to learn."""
    rng = np.random.default_rng(0)
    df = pumps.sample(600, replace=True, random_state=0).reset_index(drop=True)
    df["id"] = range(len(df))
    df["population"] = rng.integers(1, 2000, len(df))
    df["ward"] = rng.integers(0, 40, len(df)).astype(str)
    df[TARGET] = np.where(df["quantity"] == "dry", LABELS[2], rng.choice(LABELS[:2], len(df), p=[0.9, 0.1]))
    return df
