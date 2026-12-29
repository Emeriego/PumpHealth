"""The candidate models. Each is one pipeline from raw survey rows to a prediction."""

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBClassifier

from pumphealth.config import HIGH_CARDINALITY, LOW_CARDINALITY, RANDOM_STATE
from pumphealth.features import NUMERIC_FEATURES, build_features

FINAL_MODEL = "XGBoost"


def _encode(numeric) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False),
                LOW_CARDINALITY,
            ),
            # Thousands of funders and installers: replace each with its pumps' outcome rates.
            # TargetEncoder cross-fits, so a pump's own outcome never ends up in its own feature.
            ("target", TargetEncoder(target_type="multiclass", random_state=RANDOM_STATE), HIGH_CARDINALITY),
        ],
        verbose_feature_names_out=False,
    )


def _pipeline(model, numeric=None) -> Pipeline:
    numeric = numeric or SimpleImputer(strategy="median", add_indicator=True)
    return Pipeline([("features", FunctionTransformer(build_features)), ("encode", _encode(numeric)), ("model", model)])


def candidates(n_jobs: int = -1) -> dict[str, Pipeline]:
    scaled = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    return {
        "Always 'functional'": _pipeline(DummyClassifier(strategy="most_frequent")),
        "Logistic regression": _pipeline(LogisticRegression(max_iter=600), scaled),
        "XGBoost": _pipeline(
            XGBClassifier(
                n_estimators=250,
                learning_rate=0.1,
                max_depth=8,
                max_bin=128,
                subsample=0.8,
                colsample_bytree=0.5,
                min_child_weight=3,
                tree_method="hist",
                n_jobs=n_jobs,
                random_state=RANDOM_STATE,
            )
        ),
        "Random forest": _pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=n_jobs, random_state=RANDOM_STATE)
        ),
    }
