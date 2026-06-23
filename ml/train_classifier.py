"""Train the cancellation classifier and persist it to models/classifier.joblib."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier

from evaluate import classification_metrics, load_split

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "classifier.joblib"


def train(seed: int = 42) -> RandomForestClassifier:
    X_train, X_test, y_train, y_test, _, _ = load_split(seed=seed)

    model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = classification_metrics(y_test, preds)
    print(f"Classifier metrics: accuracy={metrics['accuracy']:.3f} f1={metrics['f1']:.3f}")

    return model


def main() -> None:
    model = train()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved classifier to {MODEL_PATH}")


if __name__ == "__main__":
    main()
