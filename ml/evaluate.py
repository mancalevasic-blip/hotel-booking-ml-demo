"""Shared data-loading and evaluation helpers for training scripts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from features import CLASSIFICATION_TARGET, REGRESSION_TARGET, encode_features

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = REPO_ROOT / "data" / "processed" / "hotel_bookings_sample.csv"
RANDOM_SEED = 42


def load_split(
    csv_path: Path = PROCESSED_DATA_PATH, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load the processed dataset and return a consistent train/test split.

    Both training scripts call this so the classifier and regressor are
    evaluated on the exact same held-out rows.
    """
    df = pd.read_csv(csv_path)
    X = encode_features(df)
    y_class = df[CLASSIFICATION_TARGET]
    y_reg = df[REGRESSION_TARGET]

    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=seed, stratify=y_class
    )
    return X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    from sklearn.metrics import mean_squared_error, r2_score

    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
    }
