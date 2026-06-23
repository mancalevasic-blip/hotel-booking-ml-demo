"""Clean and sample the raw Hotel Booking Demand dataset.

Usage:
    python ml/prepare_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from features import ALL_FEATURES, CLASSIFICATION_TARGET, REGRESSION_TARGET

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "hotel_bookings.csv"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "processed" / "hotel_bookings_sample.csv"

SAMPLE_SIZE = 5000
RANDOM_SEED = 42


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Download the Hotel Booking Demand "
            "dataset CSV and place it at this path before running prepare_data.py."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required_cols = ALL_FEATURES + [CLASSIFICATION_TARGET, REGRESSION_TARGET]
    df = df.dropna(subset=[c for c in required_cols if c in df.columns])

    # adr <= 0 or implausibly high are data errors, not real bookings.
    df = df[(df[REGRESSION_TARGET] > 0) & (df[REGRESSION_TARGET] < 5000)]

    return df


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    n = min(n, len(df))
    frac = n / len(df)
    parts = [
        group.sample(frac=frac, random_state=seed)
        for _, group in df.groupby(CLASSIFICATION_TARGET)
    ]
    sampled = pd.concat(parts)
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare(raw_path: Path, out_path: Path, sample_size: int, seed: int) -> pd.DataFrame:
    raw = load_raw(raw_path)
    cleaned = clean(raw)
    sampled = stratified_sample(cleaned, sample_size, seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    keep_cols = ALL_FEATURES + [CLASSIFICATION_TARGET, REGRESSION_TARGET]
    sampled[keep_cols].to_csv(out_path, index=False)
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    sampled = prepare(args.raw, args.out, args.sample_size, args.seed)
    cancel_rate = sampled[CLASSIFICATION_TARGET].mean()
    print(f"Wrote {len(sampled)} rows to {args.out}")
    print(f"Cancellation rate in sample: {cancel_rate:.3f}")


if __name__ == "__main__":
    main()
