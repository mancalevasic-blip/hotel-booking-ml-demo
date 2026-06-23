from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from backend.schemas import BookingInput, PredictionResponse
from ml.features import encode_features

REPO_ROOT = Path(__file__).resolve().parent.parent
CLASSIFIER_PATH = REPO_ROOT / "models" / "classifier.joblib"
REGRESSOR_PATH = REPO_ROOT / "models" / "regressor.joblib"


class ModelService:
    """Loads both model artifacts once and serves predictions from them."""

    def __init__(self, classifier_path: Path = CLASSIFIER_PATH, regressor_path: Path = REGRESSOR_PATH):
        if not classifier_path.exists() or not regressor_path.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run ml/train_classifier.py and "
                "ml/train_regressor.py before starting the backend."
            )
        self.classifier = joblib.load(classifier_path)
        self.regressor = joblib.load(regressor_path)

    def predict(self, booking: BookingInput) -> PredictionResponse:
        row = pd.DataFrame([booking.model_dump()])
        encoded = encode_features(row)

        cancellation_probability = float(self.classifier.predict_proba(encoded)[0][1])
        predicted_adr = float(self.regressor.predict(encoded)[0])

        return PredictionResponse(
            cancellation_probability=cancellation_probability,
            predicted_adr=round(predicted_adr, 2),
        )
