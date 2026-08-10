from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor

from preprocessing import (
    FULL_CAT_FEATURES,
    FULL_FEATURE_COLS,
    REDUCED_CAT_FEATURES,
    REDUCED_FEATURE_COLS,
    apply_full_preprocessing,
    apply_reduced_preprocessing,
    clean_full,
    clean_reduced,
    fit_full_preprocessing,
    fit_reduced_preprocessing,
)


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATA_PATH = PROJECT_ROOT / "data" / "train-test.csv"
MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
FULL_ITERATIONS = 219
REDUCED_ITERATIONS = 241


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training file not found: {DATA_PATH}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading:", DATA_PATH)
    train = pd.read_csv(DATA_PATH)
    print("Training rows:", len(train))

    if "posted_rate" not in train.columns:
        raise ValueError("Training data must contain posted_rate.")

    y = train["posted_rate"]

    print("\nTraining full validation model...")

    full_train = clean_full(train)
    full_stats = fit_full_preprocessing(full_train)
    full_train = apply_full_preprocessing(full_train, full_stats)
    X_full = full_train[FULL_FEATURE_COLS]

    full_model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=FULL_ITERATIONS,
        learning_rate=0.03,
        depth=7,
        random_seed=RANDOM_STATE,
        verbose=50,
        allow_writing_files=False,
    )

    full_model.fit(
        X_full,
        y,
        cat_features=FULL_CAT_FEATURES,
    )

    full_model_path = MODEL_DIR / "catboost_full.cbm"
    full_model.save_model(str(full_model_path))

    full_stats_path = MODEL_DIR / "full_preprocessing.json"
    with open(full_stats_path, "w", encoding="utf-8") as f:
        json.dump(full_stats, f, indent=2)

    print("Full model saved:", full_model_path)

    print("\nTraining reduced December model...")

    reduced_train = clean_reduced(train)
    reduced_stats = fit_reduced_preprocessing(reduced_train)
    reduced_train = apply_reduced_preprocessing(
        reduced_train,
        reduced_stats,
    )
    X_reduced = reduced_train[REDUCED_FEATURE_COLS]

    reduced_model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=REDUCED_ITERATIONS,
        learning_rate=0.03,
        depth=7,
        random_seed=RANDOM_STATE,
        verbose=50,
        allow_writing_files=False,
    )

    reduced_model.fit(
        X_reduced,
        y,
        cat_features=REDUCED_CAT_FEATURES,
    )

    reduced_model_path = MODEL_DIR / "catboost_december.cbm"
    reduced_model.save_model(str(reduced_model_path))

    reduced_stats_path = MODEL_DIR / "reduced_preprocessing.json"
    with open(reduced_stats_path, "w", encoding="utf-8") as f:
        json.dump(reduced_stats, f, indent=2)

    print("Reduced model saved:", reduced_model_path)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print("Saved model artifacts to:")
    print(MODEL_DIR)


if __name__ == "__main__":
    main()