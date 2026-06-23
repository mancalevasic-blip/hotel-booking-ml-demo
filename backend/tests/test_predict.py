from fastapi.testclient import TestClient

from backend.main import app

VALID_BOOKING = {
    "lead_time": 30,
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


def test_health_returns_200_once_models_loaded():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_predict_happy_path_returns_both_predictions():
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_BOOKING)
        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["cancellation_probability"] <= 1.0
        assert body["predicted_adr"] > 0


def test_predict_boundary_values_accepted():
    booking = {**VALID_BOOKING, "lead_time": 0, "children": 0, "stays_in_week_nights": 0}
    with TestClient(app) as client:
        response = client.post("/predict", json=booking)
        assert response.status_code == 200


def test_predict_missing_required_field_returns_422():
    booking = {k: v for k, v in VALID_BOOKING.items() if k != "lead_time"}
    with TestClient(app) as client:
        response = client.post("/predict", json=booking)
        assert response.status_code == 422


def test_predict_invalid_categorical_value_returns_422():
    booking = {**VALID_BOOKING, "deposit_type": "Not A Real Deposit Type"}
    with TestClient(app) as client:
        response = client.post("/predict", json=booking)
        assert response.status_code == 422


def test_cors_blocks_disallowed_origin():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=VALID_BOOKING,
            headers={"Origin": "https://not-allowed.example.com"},
        )
        # FastAPI's CORS middleware omits the allow-origin header for a
        # disallowed origin; the browser enforces the block, not the server
        # status code, so we assert the header is absent rather than a 4xx.
        assert "access-control-allow-origin" not in response.headers
