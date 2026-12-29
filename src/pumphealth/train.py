"""Train and evaluate.

python -m pumphealth.train            train the final model, test it once on held-out pumps, save everything
python -m pumphealth.train --compare  also cross-validate every candidate model (several minutes)
"""

import argparse
import json
from datetime import date

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate, train_test_split

from pumphealth.config import APP_ASSETS, LABELS, METRICS_PATH, MODEL_PATH, RANDOM_STATE, TARGET, TEST_SIZE
from pumphealth.data import load_training_data
from pumphealth.modeling import FINAL_MODEL, candidates

SCORES = {"accuracy": "accuracy", "macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}


def encode_target(df: pd.DataFrame) -> pd.Series:
    return df[TARGET].map({label: code for code, label in enumerate(LABELS)}).astype(int)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE)


def compare(train: pd.DataFrame) -> list[dict]:
    """5-fold scores on the training pumps only.

    "known areas" mixes pumps at random. "new areas" keeps every ward in one fold, so the model is
    judged on wards it has never seen. That is the harder and more realistic question.
    """
    y = encode_target(train)
    folds = {
        "known areas": (StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), None),
        "new areas": (StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE), train["ward"]),
    }
    rows = []
    for name, model in candidates().items():
        for setting, (cv, groups) in folds.items():
            scores = cross_validate(model, train, y, cv=cv, groups=groups, scoring=SCORES)
            row = {"model": name, "setting": setting}
            for score in SCORES:
                row[score] = round(scores[f"test_{score}"].mean(), 4)
                row[f"{score}_std"] = round(scores[f"test_{score}"].std(), 4)
            rows.append(row)
            print(row, flush=True)
    return rows


def inspection_gain(test: pd.DataFrame, probabilities, shares=(0.1, 0.2, 0.3)) -> list[dict]:
    """If a team can only visit some pumps, how many of the visits find a pump that needs work?

    Dry pumps are left out: 97% of them have failed, so nobody needs a model to find those.
    """
    not_dry = test["quantity"].ne("dry").to_numpy()
    test, probabilities = test[not_dry], probabilities[not_dry]
    needs_work = test[TARGET].ne("functional").to_numpy()
    riskiest_first = probabilities[:, LABELS.index("functional")].argsort()
    rows = []
    for share in shares:
        visited = needs_work[riskiest_first[: round(len(test) * share)]]
        rows.append(
            {
                "share_visited": share,
                "visits": len(visited),
                "hit_rate": round(visited.mean(), 4),
                "hit_rate_random": round(needs_work.mean(), 4),
                "share_of_problems_found": round(visited.sum() / needs_work.sum(), 4),
            }
        )
    return rows


def evaluate(model, test: pd.DataFrame) -> dict:
    y = encode_target(test)
    probabilities = model.predict_proba(test)
    predicted = probabilities.argmax(axis=1)
    report = classification_report(y, predicted, target_names=LABELS, output_dict=True, zero_division=0)
    return {
        "pumps": len(test),
        "accuracy": round(accuracy_score(y, predicted), 4),
        "macro_f1": round(f1_score(y, predicted, average="macro"), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y, predicted), 4),
        "per_class": {
            label: {key: round(report[label][key], 4) for key in ("precision", "recall", "f1-score", "support")}
            for label in LABELS
        },
        "confusion_matrix": confusion_matrix(y, predicted).tolist(),
        "inspection": inspection_gain(test, probabilities),
    }


def district_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Totals per district for the app's map and form. Holds no single pump, so the raw data stays out of the repo."""
    located = df[df["longitude"] > 1]
    counts = df.groupby(["region", "lga"])[TARGET].value_counts().unstack(fill_value=0)[LABELS]
    summary = counts.assign(pumps=counts.sum(axis=1)).join(
        located.groupby(["region", "lga"])[["latitude", "longitude", "gps_height"]].median()
    )
    summary["basin"] = df.groupby(["region", "lga"])["basin"].agg(lambda values: values.mode().iloc[0])
    return summary.dropna().round(3).reset_index()


def failure_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Share of failed pumps by water quantity, age and payment: the findings shown in the app and README."""
    age = pd.to_datetime(df["date_recorded"]).dt.year - df["construction_year"].where(df["construction_year"] > 0)
    groups = {
        "Water quantity": df["quantity"],
        "Pump age": pd.cut(
            age.clip(lower=0),
            [-1, 5, 10, 20, 30, 100],
            labels=["0-5 years", "6-10 years", "11-20 years", "21-30 years", "Over 30 years"],
        ).astype(object),
        "Payment": df["payment"],
    }
    failed = df[TARGET].eq("non functional")
    tables = []
    for name, values in groups.items():
        table = failed.groupby(values).agg(["mean", "size"]).rename_axis("value").reset_index()
        tables.append(table.assign(factor=name))
    rates = pd.concat(tables).rename(columns={"mean": "failed_share", "size": "pumps"})
    return rates.loc[rates["value"] != "unknown", ["factor", "value", "failed_share", "pumps"]].round(4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="cross-validate every candidate model first")
    arguments = parser.parse_args()

    df = load_training_data()
    train, test = split(df)
    previous = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    comparison = compare(train) if arguments.compare else previous.get("cross_validation", [])

    model = candidates()[FINAL_MODEL].fit(train, encode_target(train))
    results = {
        "model": FINAL_MODEL,
        "trained_on": date.today().isoformat(),
        "scikit_learn": sklearn.__version__,
        "training_pumps": len(train),
        "test": evaluate(model, test),
        "cross_validation": comparison,
    }
    for path in (MODEL_PATH, METRICS_PATH, APP_ASSETS / "districts.csv"):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=("xz", 3))
    METRICS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    district_summary(train).to_csv(APP_ASSETS / "districts.csv", index=False)
    failure_rates(train).to_csv(APP_ASSETS / "failure_rates.csv", index=False)
    print(json.dumps(results["test"], indent=2))


if __name__ == "__main__":
    main()
