from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from preprocessing import (
    FULL_FEATURE_COLS,
    apply_full_preprocessing,
    clean_full,
)


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

VALIDATION_PATH = PROJECT_ROOT / "data" / "validation.csv"
TEMPLATE_PATH = PROJECT_ROOT / "data" / "validation-predictions-template.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_full.cbm"
STATS_PATH = PROJECT_ROOT / "models" / "full_preprocessing.json"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "validation_predictions.csv"


def main() -> None:
    for path in [VALIDATION_PATH, TEMPLATE_PATH, MODEL_PATH, STATS_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validation = pd.read_csv(VALIDATION_PATH)
    template = pd.read_csv(TEMPLATE_PATH)

    print("Validation rows:", len(validation))
    print("Template rows:", len(template))

    if validation["load_id"].duplicated().any():
        raise ValueError("Validation contains duplicate load_id values.")

    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Unexpected validation template columns.")

    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Validation and template load_id sets do not match.")

    with open(STATS_PATH, "r", encoding="utf-8") as f:
        preprocessing_stats = json.load(f)

    validation_processed = clean_full(validation)
    validation_processed = apply_full_preprocessing(
        validation_processed,
        preprocessing_stats,
    )
    X_validation = validation_processed[FULL_FEATURE_COLS]

    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))

    predictions = model.predict(X_validation)
    print("Predictions generated:", len(predictions))

    prediction_map = dict(zip(validation["load_id"], predictions))
    submission = template.copy()
    submission["predicted_rate"] = submission["load_id"].map(prediction_map)

    if len(submission) != 12_000:
        raise ValueError("Submission must contain exactly 12,000 rows.")

    if submission["load_id"].duplicated().any():
        raise ValueError("Duplicate load_id values found.")

    if submission["predicted_rate"].isna().any():
        raise ValueError("Missing predictions found.")

    if not np.isfinite(submission["predicted_rate"]).all():
        raise ValueError("Non-finite predictions found.")

    if (submission["predicted_rate"] <= 0).any():
        raise ValueError("Non-positive predictions found.")

    submission.to_csv(OUTPUT_PATH, index=False)

    print("\nValidation prediction QA passed.")
    print("Saved:", OUTPUT_PATH)

    print("\nPrediction summary:")
    print(submission["predicted_rate"].describe().round(2))


if __name__ == "__main__":
    main()