# Hotel Booking ML Demo — Requirements

**Date:** 2026-06-23
**Status:** Ready for planning

## Problem / Goal

Build and deploy a small full-stack ML demo, end-to-end, that's presentable as a portfolio piece via a public URL. The goal is to demonstrate real machine learning (not mocked predictions) connected to a real frontend and backend, fully deployed.

## What We're Building

A live, public web app where a visitor enters hotel booking details into a form and instantly sees two real model predictions:
1. **Classification** — will this booking be canceled? (yes/no)
2. **Regression** — what's the predicted ADR (average daily rate / price)?

Both models are trained on the same dataset, giving one coherent story instead of two unrelated demos.

## Dataset

**Hotel Booking Demand** (public Kaggle dataset, ~119k rows raw — subsample to **1,000–10,000 rows** for this project).

- **Classification target:** `is_canceled` (booking canceled or not)
- **Regression target:** `adr` (average daily rate)
- **Candidate predictor variables:** lead time, length of stay, number of guests/children, room type, deposit type, special requests, market segment, season/arrival month, previous cancellations

Exact feature set and final row count are implementation details for planning, not fixed here — but the predictor variables must have a genuine, explainable relationship to both targets (not arbitrary numeric columns).

## Functional Requirements

- **Real ML pipeline**: load and clean the real dataset, perform basic EDA, train a real classifier and a real regressor (e.g. scikit-learn), evaluate with proper metrics (accuracy/F1 for classification, R²/RMSE for regression), and persist trained model artifacts. No hardcoded or fake predictions anywhere in the pipeline.
- **Backend (FastAPI)**: REST endpoint(s) that load the saved model artifacts and serve predictions from JSON input. Includes input validation and error handling for malformed requests. CORS configured for the frontend's origin.
- **Frontend (React)**: a single interactive form where the visitor enters booking details and sees both predictions (cancellation likelihood + predicted ADR) rendered clearly after calling the backend API.
- **Deployment**: backend and frontend both deployed to free-tier hosting, reachable via a public URL, presentable as a live demo.

## Out of Scope

- A separate dataset-insights/EDA dashboard page on the frontend (predictor form only)
- Authentication, user accounts, or a database
- Guarantees on model quality beyond "predictions are real and reasonable" — no fixed accuracy/R² threshold required
- Supporting multiple datasets or domains

## Success Criteria

The project succeeds when:
- The trained models produce real, non-mocked predictions from the actual dataset
- A visitor can open the public URL, submit booking details, and see both predictions returned live from the deployed backend
- The whole stack (training → backend → frontend) is reachable online without local setup

This is a portfolio/demo project: working end-to-end on a public link is the bar, not state-of-the-art model accuracy.

## Open Questions for Planning

- Exact feature subset and final sample size (within 1,000–10,000 rows)
- Specific model algorithms (e.g. logistic regression vs. tree-based classifier; linear vs. tree-based regressor)
- Specific free-tier hosting choice for backend (e.g. Render/Railway) and frontend (e.g. Vercel/Netlify)
- How/where the trained model artifacts are stored and loaded by the deployed backend (committed to repo vs. generated at build time)

## Assumptions

- "Real machine learning" means actual training against the dataset with evaluation metrics, not synthetic or rule-based stand-ins
- No fixed deadline or external stakeholder — this is a self-directed demo/portfolio project
