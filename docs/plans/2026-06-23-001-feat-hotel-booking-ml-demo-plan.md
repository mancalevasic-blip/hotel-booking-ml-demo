# feat: Hotel Booking ML Demo (classifier + regressor, full-stack, deployed)

**Date:** 2026-06-23
**Origin:** docs/brainstorms/2026-06-23-hotel-booking-ml-demo-requirements.md
**Depth:** Standard

---

## Summary

Build a full-stack ML demo around the Hotel Booking Demand dataset: a real classifier (`is_canceled`) and a real regressor (`adr`) trained on a ~5,000-row sample, served by a FastAPI backend, consumed by a single-page React form, and deployed publicly (Render + Vercel) so a visitor can submit booking details and see both predictions live.

---

## Problem Frame

The goal (see origin) is a presentable, working, real end-to-end ML demo — not state-of-the-art accuracy. Success is: real training, real predictions, reachable on a public URL, no local setup required to view it.

---

## Requirements Traceability

- Real ML pipeline, no mocked predictions → U1, U2
- FastAPI backend serving both models via REST → U3
- React frontend, single interactive predictor form → U4
- CORS + input validation/error handling → U3
- Public deployment, free-tier hosting → U5
- Out of scope: EDA dashboard page, auth, database, fixed accuracy threshold (see origin Scope Boundaries) — not built in any unit below

---

## Key Technical Decisions

1. **Dataset sampling**: stratified sample of ~5,000 rows from the public Hotel Booking Demand CSV, preserving the cancellation rate distribution. Rationale: within the 1,000–10,000 row requirement, large enough for stable RandomForest training, small enough to keep the repo and training step fast.
2. **Models**: `RandomForestClassifier` for cancellation, `RandomForestRegressor` for ADR. Rationale: handles mixed categorical/numeric features without heavy preprocessing, gives feature-importance output useful for sanity-checking the demo, no need for the user to tune hyperparameters extensively for a portfolio-grade bar.
3. **Artifact handoff**: models are trained offline by a one-time script and the resulting `.joblib` files are committed to the repo under `models/`. The backend loads them at startup. Rationale: avoids needing a training step in the deploy pipeline or any persistent storage/database; artifacts are small (a few MB) and safe to commit for a demo project.
4. **Single combined prediction endpoint**: one `POST /predict` endpoint returns both the cancellation prediction and the ADR prediction from one request payload, since both models share the same input schema. Rationale: simpler frontend integration than two round-trips; the underlying feature set is identical for both targets.
5. **Deployment topology**: backend on Render (free web service, Python runtime), frontend on Vercel (static React build). Rationale: both have generous free tiers, straightforward GitHub-connected deploys, and clean separation of concerns; CORS is the only cross-origin work needed.

---

## High-Level Technical Design

```mermaid
flowchart LR
    subgraph Offline Training
        A[Raw hotel_bookings.csv] --> B[prepare_data.py: clean + sample ~5k rows]
        B --> C[train_classifier.py]
        B --> D[train_regressor.py]
        C --> E[models/classifier.joblib]
        D --> F[models/regressor.joblib]
    end

    subgraph Backend - Render
        E --> G[FastAPI app]
        F --> G
        G -->|POST /predict| H[(JSON response:\ncancel_prob, predicted_adr)]
    end

    subgraph Frontend - Vercel
        I[BookingForm] -->|fetch POST| G
        H --> I
    end

    User((Visitor)) --> I
```

---

## Output Structure

```text
.
├── data/
│   ├── raw/                      # original downloaded dataset (gitignored if large)
│   └── processed/
│       └── hotel_bookings_sample.csv
├── ml/
│   ├── prepare_data.py
│   ├── features.py               # shared feature list/encoding logic
│   ├── train_classifier.py
│   ├── train_regressor.py
│   └── evaluate.py
├── models/
│   ├── classifier.joblib
│   └── regressor.joblib
├── backend/
│   ├── main.py
│   ├── schemas.py
│   ├── model_loader.py
│   ├── requirements.txt
│   └── tests/
│       └── test_predict.py
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/BookingForm.jsx
│   │   └── api.js
│   ├── package.json
│   └── vite.config.js (or equivalent)
├── render.yaml
└── README.md
```

---

## Implementation Units

### U1. Data Preparation

**Goal:** Produce a clean, sampled, feature-ready dataset from the public Hotel Booking Demand CSV.

**Requirements:** Real ML pipeline (no mocked data); dataset sized 1,000–10,000 rows with meaningful predictor variables.

**Dependencies:** None.

**Files:**
- `ml/prepare_data.py` (create)
- `ml/features.py` (create)
- `data/processed/hotel_bookings_sample.csv` (generated output)
- `ml/tests/test_prepare_data.py` (create)

**Approach:**
- Load the raw dataset (downloaded once into `data/raw/`).
- Drop rows with missing critical fields (e.g. missing `country` or `adr` outliers like negative/zero-with-no-stay rows).
- Stratified-sample ~5,000 rows preserving the `is_canceled` class ratio.
- Select predictor variables with genuine signal for both targets: `lead_time`, `stays_in_week_nights`, `stays_in_weekend_nights`, `adults`, `children`, `babies`, `meal`, `market_segment`, `distribution_channel`, `reserved_room_type`, `deposit_type`, `customer_type`, `total_of_special_requests`, `previous_cancellations`, `arrival_date_month`.
- Encode categoricals consistently (shared logic in `ml/features.py` so backend inference uses the identical encoding).
- Split into train/test (80/20) with a fixed random seed for reproducibility.

**Patterns to follow:** None yet (greenfield repo) — this unit establishes the convention for the rest of the ML code (plain scripts, no notebook dependency, deterministic seeds).

**Test scenarios:**
- Happy path: running the script on a small fixture CSV produces a sample with the expected row count and no nulls in selected feature columns.
- Edge case: rows with missing `adr` or negative `adr` are excluded.
- Edge case: class balance of `is_canceled` in the sample is within a reasonable tolerance of the source distribution.
- Error path: missing raw CSV file raises a clear error rather than failing silently downstream.

**Verification:** Script runs end-to-end on the raw CSV and produces `data/processed/hotel_bookings_sample.csv` with row count in [1000, 10000] and no missing values in the selected feature columns.

---

### U2. Model Training & Evaluation

**Goal:** Train and persist a real classifier and a real regressor on the prepared dataset, with documented evaluation metrics.

**Requirements:** Real ML pipeline, evaluated with proper metrics, no mocked predictions.

**Dependencies:** U1.

**Files:**
- `ml/train_classifier.py` (create)
- `ml/train_regressor.py` (create)
- `ml/evaluate.py` (create)
- `models/classifier.joblib` (generated output)
- `models/regressor.joblib` (generated output)
- `ml/tests/test_train.py` (create)

**Approach:**
- `train_classifier.py`: train `RandomForestClassifier` on the train split, predict on the test split, compute accuracy and F1, print/save metrics, persist model with `joblib.dump`.
- `train_regressor.py`: train `RandomForestRegressor` on the train split (target `adr`), compute R² and RMSE on the test split, persist model.
- `evaluate.py`: shared helper for loading the test split and printing a metrics summary for both models (used by both training scripts to avoid duplicating evaluation logic).
- Both scripts use the same feature encoding from `ml/features.py` (U1) so backend inference stays consistent with training.

**Patterns to follow:** Feature encoding conventions established in U1.

**Test scenarios:**
- Happy path: training on a small fixture dataset produces a model object that can predict on a held-out row without error.
- Happy path: evaluation metrics are computed and within plausible bounds (accuracy/F1 in [0,1], R² ≤ 1, RMSE ≥ 0).
- Edge case: a single-row prediction through the persisted (loaded from disk) model matches a fresh in-memory prediction — confirms `joblib` round-trip fidelity.
- Integration scenario: the encoding used during training matches what `ml/features.py` would produce for a hand-built fictitious booking, so backend inference (U3) won't silently mismatch feature order/encoding.

**Verification:** Running both training scripts produces `models/classifier.joblib` and `models/regressor.joblib`, and printed evaluation metrics are reviewed for sanity (not below trivial baselines).

---

### U3. FastAPI Backend

**Goal:** Serve both models behind a REST API that the frontend can call.

**Requirements:** Backend serves real predictions from persisted models; input validation and error handling; CORS configured for the frontend origin.

**Dependencies:** U2 (needs trained model artifacts to load).

**Files:**
- `backend/main.py` (create)
- `backend/schemas.py` (create)
- `backend/model_loader.py` (create)
- `backend/requirements.txt` (create)
- `backend/tests/test_predict.py` (create)

**Approach:**
- `backend/schemas.py`: Pydantic request model (`BookingInput`) mirroring the predictor variables from `ml/features.py`, and a response model (`PredictionResponse`) with `cancellation_probability` and `predicted_adr`.
- `backend/model_loader.py`: loads both `.joblib` artifacts once at app startup (module-level or FastAPI lifespan event), exposes a single `predict(input: BookingInput) -> PredictionResponse` function that applies the same encoding as training before calling each model.
- `backend/main.py`: FastAPI app with `POST /predict` endpoint, CORS middleware allowing the deployed frontend origin (and `localhost` for local dev), and a `GET /health` endpoint for deploy verification.
- Input validation relies on Pydantic field constraints (e.g. non-negative integers for stay lengths, enum-like `Literal` types for categorical fields where the valid set is known from the dataset).
- Malformed input returns FastAPI's standard 422 with field-level detail; unexpected internal errors return a 500 with a generic message (no stack trace leakage).

**Technical design** (directional, not literal signatures):
```text
POST /predict
  body: BookingInput (lead_time, stays_in_week_nights, ..., deposit_type, ...)
  -> encode(body) using ml/features.py logic
  -> classifier.predict_proba(encoded) -> cancellation_probability
  -> regressor.predict(encoded) -> predicted_adr
  -> PredictionResponse(cancellation_probability, predicted_adr)
```

**Patterns to follow:** Shared encoding logic from `ml/features.py` (U1/U2) — do not re-implement encoding separately in the backend.

**Test scenarios:**
- Happy path: a well-formed booking payload returns 200 with both a probability in [0,1] and a positive predicted ADR.
- Edge case: boundary values (e.g. `lead_time = 0`, `children = 0`, max realistic stay length) are accepted and return sane predictions.
- Error path: missing required field returns 422 with a field-level error message.
- Error path: invalid categorical value (e.g. unknown `deposit_type`) returns 422 or a clear 400, not a 500.
- Integration scenario: `GET /health` returns 200 once models are loaded, confirming the model-loading lifecycle works end-to-end (not just unit-testable in isolation).
- Integration scenario: a request from a disallowed origin is blocked by CORS as configured (verifies middleware wiring, not just unit logic).

**Verification:** `backend/tests/test_predict.py` passes locally; manually calling `POST /predict` with `curl` against a locally running server returns a believable prediction.

---

### U4. React Frontend

**Goal:** Single interactive form where a visitor enters booking details and sees both predictions rendered.

**Requirements:** Frontend calls backend API and renders both predictions clearly; no other pages/dashboards (per origin Scope Boundaries).

**Dependencies:** U3 (needs a stable request/response contract to build against; can be developed in parallel against a mocked response and wired up once U3's contract is fixed).

**Files:**
- `frontend/src/App.jsx` (create)
- `frontend/src/components/BookingForm.jsx` (create)
- `frontend/src/api.js` (create)
- `frontend/package.json` (create)
- `frontend/src/components/BookingForm.test.jsx` (create)

**Approach:**
- `BookingForm.jsx`: form fields matching `BookingInput` (U3) — numeric inputs for lead time/stay lengths/guests, dropdowns for categorical fields (deposit type, market segment, room type, etc.).
- `api.js`: a single `predictBooking(formValues)` function wrapping `fetch(POST /predict)`, with the backend base URL read from an environment variable (`VITE_API_URL` or equivalent) so it can point to `localhost` in dev and the deployed Render URL in production.
- On submit: show a loading state, call the API, render `cancellation_probability` (e.g. as a percentage with a short qualitative label like "Likely to cancel" / "Likely to stay") and `predicted_adr` (formatted as currency) once the response returns.
- On error (network failure or non-2xx response): show an inline error message instead of a blank/broken state.

**Patterns to follow:** None yet (greenfield) — keep the component structure flat and simple; no global state management needed for a single form.

**Test scenarios:**
- Happy path: submitting valid form values calls the API with the expected payload shape and renders both prediction values.
- Edge case: submitting with default/minimum field values doesn't crash the form.
- Error path: a failed API call (mocked network error or 500) renders a visible error message rather than failing silently.
- Error path: a 422 validation error from the backend is surfaced to the user in a readable way (not a raw JSON dump).

**Verification:** Running the frontend locally against the locally running backend (U3), submitting the form returns and displays real predictions.

---

### U5. Deployment

**Goal:** Backend and frontend are both reachable on the public internet.

**Requirements:** Public deployment on free-tier hosting; full stack reachable without local setup.

**Dependencies:** U3, U4 (both must work locally first).

**Files:**
- `render.yaml` (create) — Render service definition for the FastAPI backend
- `backend/requirements.txt` (verify present from U3)
- `frontend/.env.production` (create) — sets `VITE_API_URL` (or equivalent) to the deployed Render URL
- `README.md` (create) — deployment instructions and live demo link placeholder

**Approach:**
- Backend: `render.yaml` defines a Python web service, build command (`pip install -r backend/requirements.txt`), start command (`uvicorn backend.main:app --host 0.0.0.0 --port $PORT`). Render free tier auto-deploys from the connected GitHub repo.
- Frontend: connect the repo to Vercel, set the root directory to `frontend/`, set `VITE_API_URL` (or equivalent) as a Vercel environment variable pointing at the Render backend's public URL.
- Update `backend/main.py` CORS allow-list to include the deployed Vercel domain once known (placeholder + final update after first deploy).
- Verify the live frontend can successfully call the live backend (cross-origin request actually succeeds, not just that both services are individually reachable).

**Patterns to follow:** None — first deployment for this repo.

**Test scenarios:**
- Test expectation: none — this unit is infrastructure/config, not behavioral code. Verification is manual (below) rather than automated tests.

**Verification:**
- Backend public URL responds to `GET /health` with 200.
- Frontend public URL loads the form.
- Submitting the form on the deployed frontend returns a real prediction from the deployed backend (confirms CORS and environment wiring end-to-end).

---

## Scope Boundaries

**In scope:** everything in U1–U5 above.

**Out of scope (per origin):**
- EDA/dataset-insights dashboard page on the frontend
- Authentication, user accounts, database
- Fixed accuracy/R² threshold as a release gate
- Supporting additional datasets or domains

**Deferred to Follow-Up Work:**
- Hyperparameter tuning beyond RandomForest defaults (not needed for the stated portfolio bar)
- CI pipeline for automated retraining (out of scope for a one-shot demo)

---

## Risks & Dependencies

- **Public dataset availability/licensing**: the Hotel Booking Demand CSV must be sourced from a stable public location (e.g. Kaggle) — confirm download access works before U1 starts; if Kaggle requires auth, document the manual download step in `README.md`.
- **Render/Vercel free-tier cold starts**: free-tier backend services may sleep when idle, causing the first request after inactivity to be slow. Acceptable for a demo; worth a one-line note in `README.md` so it isn't mistaken for a bug.
- **Feature encoding drift**: training-time encoding and inference-time encoding must stay identical (mitigated by sharing `ml/features.py` between U1/U2 and U3).

---

## Open Questions (Deferred to Implementation)

- Exact final feature list may be trimmed during U1 if some columns show too many missing values in practice.
- Exact Render/Vercel config values (service names, URLs) are only knowable once the first deploy is attempted.
