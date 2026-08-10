from __future__ import annotations

import numpy as np
import pandas as pd


FULL_FEATURE_COLS = [
    "pickup", "delivery", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "distance", "equipment",
    "weight", "market_index", "quote_signal",
    "weight_missing", "weight_negative", "market_index_missing",
    "month", "day_of_week", "day_of_year", "days_since_start",
]

FULL_CAT_FEATURES = ["pickup", "delivery", "equipment"]

REDUCED_FEATURE_COLS = [
    "pickup", "delivery", "distance", "equipment", "weight",
    "weight_missing", "weight_negative",
    "month", "day_of_week", "day_of_year", "days_since_start",
]

REDUCED_CAT_FEATURES = ["pickup", "delivery", "equipment"]


def clean_weight(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight_negative"] = (df["weight"] < 0).astype(int)
    df.loc[df["weight"] < 0, "weight"] = np.nan
    return df


def clean_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["pickup", "delivery", "equipment"]:
        df[col] = df[col].fillna("__MISSING__").astype(str)
    return df


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["days_since_start"] = (
        df["date"] - pd.Timestamp("2025-01-01")
    ).dt.days
    return df


def clean_full(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_weight(df)
    df = clean_categories(df)
    df = add_date_features(df)
    df["market_index_missing"] = df["market_index"].isna().astype(int)
    return df


def fit_full_preprocessing(train_df: pd.DataFrame) -> dict:
    return {
        "weight_median": float(train_df["weight"].median()),
        "market_index_median": float(train_df["market_index"].median()),
    }


def apply_full_preprocessing(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    df["weight"] = df["weight"].fillna(stats["weight_median"])
    df["market_index"] = df["market_index"].fillna(
        stats["market_index_median"]
    )
    return df


def clean_reduced(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_weight(df)
    df = clean_categories(df)
    df = add_date_features(df)
    return df


def fit_reduced_preprocessing(train_df: pd.DataFrame) -> dict:
    return {
        "weight_median": float(train_df["weight"].median()),
    }


def apply_reduced_preprocessing(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    df = df.copy()
    df["weight"] = df["weight"].fillna(stats["weight_median"])
    return df