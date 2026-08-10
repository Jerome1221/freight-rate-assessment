from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from preprocessing import (
    REDUCED_FEATURE_COLS,
    apply_reduced_preprocessing,
    clean_reduced,
)


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

INPUT_PATH = PROJECT_ROOT / "data" / "december-chart-inputs.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_december.cbm"
STATS_PATH = PROJECT_ROOT / "models" / "reduced_preprocessing.json"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "december_chart_inputs.csv"

EXPECTED_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate",
]


def main() -> None:
    for path in [INPUT_PATH, MODEL_PATH, STATS_PATH]:
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    december = pd.read_csv(INPUT_PATH)
    print("December rows:", len(december))

    if list(december.columns) != EXPECTED_COLUMNS:
        raise ValueError("Unexpected December input schema.")

    if len(december) != 31:
        raise ValueError("December input must contain 31 rows.")

    with open(STATS_PATH, "r", encoding="utf-8") as f:
        preprocessing_stats = json.load(f)

    december_processed = clean_reduced(december)
    december_processed = apply_reduced_preprocessing(
        december_processed,
        preprocessing_stats,
    )
    X_december = december_processed[REDUCED_FEATURE_COLS]

    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))

    predictions = model.predict(X_december)
    print("Predictions generated:", len(predictions))

    output = december.copy()
    output["predicted_rate"] = predictions

    if list(output.columns) != EXPECTED_COLUMNS:
        raise ValueError("December output schema changed.")

    if len(output) != 31:
        raise ValueError("December output must contain 31 rows.")

    if output["predicted_rate"].isna().any():
        raise ValueError("Missing December predictions found.")

    if not np.isfinite(output["predicted_rate"]).all():
        raise ValueError("Non-finite December predictions found.")

    if (output["predicted_rate"] <= 0).any():
        raise ValueError("Non-positive December predictions found.")

    output.to_csv(OUTPUT_PATH, index=False)

    print("\nDecember prediction QA passed.")
    print("Saved:", OUTPUT_PATH)

    print("\nPrediction summary:")
    print(output["predicted_rate"].describe().round(2))


if __name__ == "__main__":
    main()