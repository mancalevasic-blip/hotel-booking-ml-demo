from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.model_loader import ModelService
from backend.schemas import BookingInput, PredictionResponse

model_service: ModelService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_service
    model_service = ModelService()
    yield


app = FastAPI(title="Hotel Booking ML Demo API", lifespan=lifespan)

allowed_origins = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    if model_service is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(booking: BookingInput) -> PredictionResponse:
    if model_service is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    try:
        return model_service.predict(booking)
    except Exception as exc:  # noqa: BLE001 - convert any inference failure to a clean 500
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
