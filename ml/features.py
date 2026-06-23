"""Shared feature schema and encoding used by both training and the backend.

Keeping this in one module guarantees the encoding applied during training
matches the encoding applied to live inference requests.
"""

from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "total_of_special_requests",
]

CATEGORICAL_FEATURES = [
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "arrival_date_month",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CLASSIFICATION_TARGET = "is_canceled"
REGRESSION_TARGET = "adr"

# Known category values, derived from the source dataset. Used both to build
# stable one-hot encoding columns and to validate inference-time input.
CATEGORY_VALUES: dict[str, list[str]] = {
    "meal": ["BB", "FB", "HB", "SC", "Undefined"],
    "market_segment": [
        "Direct",
        "Corporate",
        "Online TA",
        "Offline TA/TO",
        "Complementary",
        "Groups",
        "Undefined",
        "Aviation",
    ],
    "distribution_channel": ["Direct", "Corporate", "TA/TO", "Undefined", "GDS"],
    "reserved_room_type": list("ABCDEFGHL") + ["P"],
    "deposit_type": ["No Deposit", "Refundable", "Non Refund"],
    "customer_type": ["Transient", "Contract", "Transient-Party", "Group"],
    "arrival_date_month": [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ],
}


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode raw feature columns into a fixed, model-ready numeric frame.

    Produces one column per numeric feature plus one one-hot column per known
    category value, in a stable column order. Unknown category values map to
    all-zero one-hot columns for that feature (handled gracefully rather than
    raising) so a single malformed field doesn't break the whole prediction.
    """
    encoded = pd.DataFrame(index=df.index)

    for col in NUMERIC_FEATURES:
        encoded[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    for col in CATEGORICAL_FEATURES:
        for value in CATEGORY_VALUES[col]:
            encoded[f"{col}__{value}"] = (df[col] == value).astype(int)

    return encoded


def encoded_columns() -> list[str]:
    """The full, ordered list of columns produced by encode_features."""
    cols = list(NUMERIC_FEATURES)
    for col in CATEGORICAL_FEATURES:
        cols.extend(f"{col}__{value}" for value in CATEGORY_VALUES[col])
    return cols
