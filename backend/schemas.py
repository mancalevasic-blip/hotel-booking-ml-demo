from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ml.features import CATEGORY_VALUES


class BookingInput(BaseModel):
    lead_time: int = Field(..., ge=0, le=800, description="Days between booking and arrival")
    stays_in_weekend_nights: int = Field(..., ge=0, le=20)
    stays_in_week_nights: int = Field(..., ge=0, le=40)
    adults: int = Field(..., ge=0, le=10)
    children: int = Field(0, ge=0, le=10)
    babies: int = Field(0, ge=0, le=10)
    previous_cancellations: int = Field(0, ge=0, le=50)
    total_of_special_requests: int = Field(0, ge=0, le=10)

    meal: Literal[*CATEGORY_VALUES["meal"]]  # type: ignore[valid-type]
    market_segment: Literal[*CATEGORY_VALUES["market_segment"]]  # type: ignore[valid-type]
    distribution_channel: Literal[*CATEGORY_VALUES["distribution_channel"]]  # type: ignore[valid-type]
    reserved_room_type: Literal[*CATEGORY_VALUES["reserved_room_type"]]  # type: ignore[valid-type]
    deposit_type: Literal[*CATEGORY_VALUES["deposit_type"]]  # type: ignore[valid-type]
    customer_type: Literal[*CATEGORY_VALUES["customer_type"]]  # type: ignore[valid-type]
    arrival_date_month: Literal[*CATEGORY_VALUES["arrival_date_month"]]  # type: ignore[valid-type]


class PredictionResponse(BaseModel):
    cancellation_probability: float
    predicted_adr: float
