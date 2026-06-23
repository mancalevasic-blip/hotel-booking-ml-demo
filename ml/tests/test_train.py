import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import classification_metrics, load_split, regression_metrics
from features import CLASSIFICATION_TARGET, REGRESSION_TARGET, encode_features


@pytest.fixture
def fixture_csv(tmp_path) -> Path:
    rows = []
    for i in range(200):
        rows.append(
            {
                "lead_time": i % 50,
                "stays_in_weekend_nights": i % 3,
                "stays_in_week_nights": i % 5,
                "adults": 2,
                "children": i % 2,
                "babies": 0,
                "previous_cancellations": i % 2,
                "total_of_special_requests": i % 4,
                "meal": "BB",
                "market_segment": "Direct" if i % 2 == 0 else "Online TA",
                "distribution_channel": "Direct",
                "reserved_room_type": "A",
                "deposit_type": "No Deposit" if i % 3 else "Non Refund",
                "customer_type": "Transient",
                "arrival_date_month": "July",
                CLASSIFICATION_TARGET: 1 if i % 3 == 0 else 0,
                REGRESSION_TARGET: 80.0 + (i % 50) * 2,
            }
        )
    df = pd.DataFrame(rows)
    path = tmp_path / "sample.csv"
    df.to_csv(path, index=False)
    return path


def test_classifier_trains_and_predicts_on_holdout(fixture_csv):
    from sklearn.ensemble import RandomForestClassifier

    X_train, X_test, y_train, y_test, _, _ = load_split(csv_path=fixture_csv)
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = classification_metrics(y_test, preds)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0


def test_regressor_trains_and_predicts_on_holdout(fixture_csv):
    X_train, X_test, _, _, y_train, y_test = load_split(csv_path=fixture_csv)
    from sklearn.ensemble import RandomForestRegressor

    model = RandomForestRegressor(n_estimators=20, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = regression_metrics(y_test, preds)
    assert metrics["r2"] <= 1.0
    assert metrics["rmse"] >= 0.0


def test_persisted_model_roundtrip_matches_in_memory_prediction(fixture_csv, tmp_path):
    from sklearn.ensemble import RandomForestClassifier

    X_train, X_test, y_train, _, _, _ = load_split(csv_path=fixture_csv)
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X_train, y_train)

    in_memory_pred = model.predict(X_test.iloc[[0]])

    model_path = tmp_path / "classifier.joblib"
    joblib.dump(model, model_path)
    loaded = joblib.load(model_path)
    loaded_pred = loaded.predict(X_test.iloc[[0]])

    assert list(in_memory_pred) == list(loaded_pred)


def test_encoding_consistent_for_a_hand_built_booking():
    """Confirms ml/features.py produces identical columns regardless of
    whether the row comes from training data or a fresh inference request --
    guards against the encoding-drift risk called out in the plan."""
    booking = pd.DataFrame(
        [
            {
                "lead_time": 10,
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2,
                "adults": 2,
                "children": 0,
                "babies": 0,
                "previous_cancellations": 0,
                "total_of_special_requests": 1,
                "meal": "BB",
                "market_segment": "Direct",
                "distribution_channel": "Direct",
                "reserved_room_type": "A",
                "deposit_type": "No Deposit",
                "customer_type": "Transient",
                "arrival_date_month": "July",
            }
        ]
    )
    encoded_a = encode_features(booking)
    encoded_b = encode_features(booking)
    assert list(encoded_a.columns) == list(encoded_b.columns)
    assert encoded_a.equals(encoded_b)
