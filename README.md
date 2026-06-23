# Hotel Booking ML Demo

A full-stack demo: a real classifier (predicts booking cancellation) and a
real regressor (predicts ADR / nightly rate), trained on a sample of the
public [Hotel Booking Demand](https://www.sciencedirect.com/science/article/pii/S2352340918315191)
dataset, served by a FastAPI backend and a React frontend.

**Live demo:** _add the deployed frontend URL here once deployed_

## Architecture

```
data/raw/hotel_bookings.csv  -->  ml/prepare_data.py  -->  data/processed/hotel_bookings_sample.csv
                                                                |
                                                +---------------+---------------+
                                                |                               |
                                    ml/train_classifier.py          ml/train_regressor.py
                                                |                               |
                                  models/classifier.joblib       models/regressor.joblib
                                                |                               |
                                                +---------------+---------------+
                                                                |
                                                      backend/main.py (FastAPI)
                                                          POST /predict
                                                                |
                                                  frontend/ (React) BookingForm
```

## Local development

### 1. Train the models (one-time, or to retrain)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt pytest

# Download the raw dataset CSV to data/raw/hotel_bookings.csv, then:
cd ml
python prepare_data.py
python train_classifier.py
python train_regressor.py
cd ..
```

Pretrained model artifacts (`models/classifier.joblib`, `models/regressor.joblib`)
and the processed sample (`data/processed/hotel_bookings_sample.csv`) are
already committed to this repo, so this step is only needed if you want to
retrain.

### 2. Run the backend

```bash
source .venv/bin/activate
ALLOWED_ORIGINS="http://localhost:5174" uvicorn backend.main:app --port 8000
```

### 3. Run the frontend

```bash
cd frontend
npm install
VITE_API_URL=http://127.0.0.1:8000 npm run dev
```

Open the printed local URL (e.g. `http://localhost:5174`), fill in the form, and click **Predict**.

## Tests

```bash
# Python (data prep, training, backend)
source .venv/bin/activate
python -m pytest ml/tests backend/tests -q

# Frontend
cd frontend && npm test
```

## Deployment

- **Backend**: deployed to [Render](https://render.com) using `render.yaml`.
  Connect this repo, set the `ALLOWED_ORIGINS` environment variable to the
  deployed frontend's URL once known.
- **Frontend**: deployed to [Vercel](https://vercel.com) with the project
  root set to `frontend/`. Set `VITE_API_URL` to the deployed Render backend
  URL (see `frontend/.env.production`).

Render's free tier sleeps when idle — the first request after inactivity may
take a few seconds to respond while the service wakes up. This is expected
and not a bug.

## Model performance

On the held-out test split of the ~5,000-row sample:

- Classifier (cancellation): accuracy 0.79, F1 0.68
- Regressor (ADR): R² 0.62, RMSE $28.20

This is a portfolio/demo project — the bar is a real, working, deployed
pipeline, not state-of-the-art accuracy.
