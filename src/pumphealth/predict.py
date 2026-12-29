"""Load the trained model and make predictions with readable labels."""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from pumphealth.config import LABELS, MODEL_PATH
from pumphealth.data import check_columns


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run: python -m pumphealth.train")
    return joblib.load(path)


def predict(df: pd.DataFrame, model: Pipeline | None = None) -> pd.DataFrame:
    """One row per pump: the predicted status and the probability of each status, on the same index as df."""
    check_columns(df)
    model = model or load_model()
    probabilities = pd.DataFrame(model.predict_proba(df), index=df.index, columns=LABELS)
    result = probabilities.add_prefix("p_").rename(columns=lambda name: name.replace(" ", "_"))
    result.insert(0, "prediction", probabilities.idxmax(axis=1))
    return result
