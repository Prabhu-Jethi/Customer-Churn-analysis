# Step-Wise Alteration Plan & Engineering Backlog — ChurnIQ

This document tracks the completed step-wise enhancements elevating ChurnIQ from a single-customer prediction dashboard into a full **Prescriptive Retention Intelligence Platform**.

---

## Completed V2 Implementation

### Step 1 — Documentation & Repository Tracking
- [x] Removed `docs/` from `.gitignore` so all `README.md` documentation links resolve publicly on GitHub.
- [x] Updated `PRD.md`, `ARCHITECTURE.md`, `API_DOCUMENTATION.md`, `DESIGN.md`, `USER_FLOWS.md`, `TASKS.md`, and `ACCEPTANCE_CRITERIA.md` with V2 specifications.

### Step 2 — Backend ML Calibration, Closed-Loop Recommendations & Prescriptive APIs (`churn-backend/`)
- [x] **Step 2.1 — Optional Behavioral Telemetry Overrides & Smooth Calibration (`schemas/prediction.py`, `services/prediction_services.py`):** Added optional 30-day behavioral fields (`usage_change_30d`, `avg_login_count_30`, `support_tickets_count_30`) to `CustomerData` and smoothed `estimate_behavioral_features()` cohort interpolation across tenure (`95% -> 89% -> 85% -> 60% -> 36–39%`).
- [x] **Step 2.2 — Closed-Loop SHAP Recommendations (`services/recommendation_service.py`):** Wired `drivers` into `generate_recommendations()` via `_driver_led_action()` so the primary risk-increasing SHAP driver surfaces directly as a prioritized retention insight (`flake8` complexity clean).
- [x] **Step 2.3 — Cached Customer Lookup & Cohort Explorer (`services/feature_service.py`, `main.py`):** Cached `master_training_data.csv` via `@lru_cache` and exposed `GET /customers` + `GET /customers/{customer_id}` (`404` on unknown ID).
- [x] **Step 2.4 — Expanded Cohort & Global Model Analytics (`GET /analytics`):** Added `tenure_cohorts`, `internet_services`, `payment_methods`, `monthly_revenue_at_risk`, `annual_revenue_at_risk`, and `top_model_drivers` (`RandomForestClassifier.feature_importances_`).
- [x] **Step 2.5 — What-If Retention Simulator & Batch Scoring (`POST /simulate`, `POST /predict/batch`):** Implemented counterfactual offer simulation (before/after risk delta + annualized expected revenue saved) and vectorized batch scoring (`1..200` accounts).

### Step 3 — Frontend Workspace & Prescriptive UX (`churn-frontend/`)
- [x] **Step 3.1 — Real Telco Customer Loader & Behavioral Telemetry Controls (`page.jsx`, `globals.css`):** Added `GET /customers` selector loading full profiles + dynamic `customerID` header, plus toggleable **Behavioral Signals (30d)** sliders (`usage_change_30d`, `avg_login_count_30`, `support_tickets_count_30`).
- [x] **Step 3.2 — Interactive What-If Retention Simulator:** Added inline offer controls (contract upgrade, tech support, online security, auto-pay, loyalty discount) calling `POST /simulate`.
- [x] **Step 3.3 — Expanded Analytics & Cost-Benefit ROI Explorer:** Added cohort breakdowns, global RF driver bars, revenue-at-risk metrics, and interactive offer-cost vs LTV break-even threshold sliders.
- [x] **Step 3.4 — Batch CSV Cohort Scoring (`Batch CSV`) & Persistent History:** Added browser CSV parser + 10-customer sample cohort scorer + CSV export, and persisted `predictionHistory` in `localStorage` with Clear support.

### Step 4 — Automated Verification & Quality Gates
- [x] Expanded `churn-backend/tests/test_api.py` to `12` unit + ASGI tests covering all new endpoints and edge cases (`12/12 OK`).
- [x] Verified strict `flake8` (`0` issues), `uv pip compile --universal` (`33` packages resolved cleanly), offline `npm run build` (`exit 0`), and live local `uvicorn` HTTP checks across `/health`, `/analytics`, `/customers`, `/predict`, `/simulate`, and `/predict/batch`.

---

## Future Phase 3 Ideas (Optional Beyond Current Scope)

- [ ] **PostgreSQL Outcome Feedback Loop:** Persist intervention outcomes (`Retained` vs `Churned`) in Postgres (`docs/DATABASE_SCHEMA.md`) to measure real retention lift over time.
- [ ] **Leakage-Free Behavioral Telemetry & Calibration:** Decouple synthetic log generation (`simulation/customer_behavior.py`) from direct target conditioning and add `CalibratedClassifierCV` comparisons.
