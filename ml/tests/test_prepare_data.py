import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import ALL_FEATURES, CLASSIFICATION_TARGET, REGRESSION_TARGET
from prepare_data import clean, load_raw, prepare, stratified_sample


def _fixture_df(n_canceled: int = 30, n_kept: int = 70) -> pd.DataFrame:
    rows = []
    for i in range(n_canceled + n_kept):
        rows.append(
            {
                "lead_time": i,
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
                CLASSIFICATION_TARGET: 1 if i < n_canceled else 0,
                REGRESSION_TARGET: 100.0 + i,
            }
        )
    return pd.DataFrame(rows)


def test_clean_drops_missing_required_columns():
    df = _fixture_df()
    df.loc[0, "lead_time"] = None
    cleaned = clean(df)
    assert cleaned["lead_time"].isna().sum() == 0
    assert len(cleaned) == len(df) - 1


def test_clean_drops_non_positive_or_implausible_adr():
    df = _fixture_df()
    df.loc[0, REGRESSION_TARGET] = 0
    df.loc[1, REGRESSION_TARGET] = -50
    df.loc[2, REGRESSION_TARGET] = 9999
    cleaned = clean(df)
    assert (cleaned[REGRESSION_TARGET] > 0).all()
    assert (cleaned[REGRESSION_TARGET] < 5000).all()


def test_stratified_sample_preserves_class_balance_within_tolerance():
    df = _fixture_df(n_canceled=30, n_kept=70)
    sampled = stratified_sample(df, n=50, seed=42)
    original_rate = df[CLASSIFICATION_TARGET].mean()
    sampled_rate = sampled[CLASSIFICATION_TARGET].mean()
    assert abs(original_rate - sampled_rate) < 0.1


def test_load_raw_missing_file_raises_clear_error(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_raw(missing)


def test_prepare_end_to_end_produces_clean_sample(tmp_path):
    df = _fixture_df(n_canceled=30, n_kept=70)
    raw_path = tmp_path / "raw.csv"
    out_path = tmp_path / "out.csv"
    df.to_csv(raw_path, index=False)

    result = prepare(raw_path, out_path, sample_size=60, seed=42)

    assert out_path.exists()
    written = pd.read_csv(out_path)
    assert set(ALL_FEATURES + [CLASSIFICATION_TARGET, REGRESSION_TARGET]) <= set(written.columns)
    assert written[ALL_FEATURES].isna().sum().sum() == 0
    assert len(result) <= 60
