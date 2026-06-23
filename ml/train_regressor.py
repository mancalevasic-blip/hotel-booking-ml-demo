"""Train the ADR (price) regressor and persist it to models/regressor.joblib."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor

from evaluate import load_split, regression_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "regressor.joblib"


def train(seed: int = 42) -> RandomForestRegressor:
    X_train, X_test, _, _, y_train, y_test = load_split(seed=seed)

    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=seed)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = regression_metrics(y_test, preds)
    print(f"Regressor metrics: r2={metrics['r2']:.3f} rmse={metrics['rmse']:.2f}")

    return model


def main() -> None:
    model = train()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved regressor to {MODEL_PATH}")


if __name__ == "__main__":
    main()
