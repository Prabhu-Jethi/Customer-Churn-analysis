# Acceptance Criteria — ChurnIQ

This specification defines verifiable **Given / When / Then** criteria for ChurnIQ production readiness, reflecting observed verification across V2 enhancements.

---

## 1. API & Health Endpoints

| ID | Criterion | Verification Target | Verification Status |
| :--- | :--- | :--- | :---: |
| **AC-API-01** | **Given** FastAPI runs, **When** `GET /health` or `GET /` is requested, **Then** HTTP `200` returns healthy status JSON with CORS headers. | `churn-backend/main.py` (`test_health_and_root_endpoints`) | **PASS** |
| **AC-API-02** | **Given** `GET /analytics` is called, **Then** HTTP `200` returns `total_customers=7043`, `overall_churn_rate=26.5`, `contracts`, `tenure_cohorts`, `internet_services`, `payment_methods`, `monthly_revenue_at_risk`, `annual_revenue_at_risk`, and `top_model_drivers`. | `GET /analytics` (`test_expanded_analytics_endpoint`) | **PASS** |
| **AC-API-03** | **Given** `GET /customers` and `GET /customers/{id}`, **When** valid vs unknown IDs are requested, **Then** valid requests return real Telco + behavioral snapshots and unknown IDs return `404`. | `GET /customers` (`test_customers_listing_and_lookup`) | **PASS** |
| **AC-API-04** | **Given** an invalid categorical enum or negative `tenure`, **When** `POST /predict` is called, **Then** API returns HTTP `422`. | `schemas/prediction.py` (`test_invalid_inputs_return_422`) | **PASS** |
| **AC-API-05** | **Given** `POST /simulate` with an intervention (`Contract="Two year"`, `TechSupport="Yes"`, `discount_pct=10`), **Then** API returns baseline vs simulated probability, negative `risk_delta_pct`, and positive `expected_annual_revenue_saved`. | `POST /simulate` (`test_what_if_retention_simulation`) | **PASS** |
| **AC-API-06** | **Given** `POST /predict/batch` with customer payloads, **Then** API returns cohort counts, `total_annual_revenue_at_risk`, and descending risk-sorted rows (or `422` when empty). | `POST /predict/batch` (`test_batch_prediction_endpoint`) | **PASS** |

---

## 2. ML Model Quality, Behavioral Overrides & Recommendations

| ID | Criterion | Verification Target | Verification Status |
| :--- | :--- | :--- | :---: |
| **AC-ML-01** | **Given** the held-out 20% test split (`n=1,407`) of `master_training_data.csv`, **When** evaluating `models/model.pkl`, **Then** `ROC-AUC >= 0.90` and `F1 >= 0.72`. | `training/train_churn_model.py` | **PASS (`0.9232` AUC)** |
| **AC-ML-02** | **Given** High / Medium / Low risk customer payloads, **When** `POST /predict` executes, **Then** probabilities progress smoothly across tenure/contract (`high >= 0.50`, `0.25 <= medium < 0.50`, `low < 0.25`). | `services/prediction_services.py` (`test_predict_risk_tiers_and_behavioral_overrides`) | **PASS** |
| **AC-ML-03** | **Given** explicit 30d behavioral overrides (`usage_change_30d`, `avg_login_count_30`, `support_tickets_count_30`), **When** `POST /predict` runs, **Then** exact overrides are preserved in model scoring and reflected in SHAP drivers. | `prediction_services.py` (`test_predict_risk_tiers_and_behavioral_overrides`) | **PASS** |
| **AC-ML-04** | **Given** SHAP `drivers` passed into `generate_recommendations()`, **Then** recommendations prioritize a `SHAP Primary Driver` insight referencing the top risk-increasing feature. | `recommendation_service.py` (`test_drivers_and_closed_loop_recommendations`) | **PASS** |

---

## 3. Frontend UI, UX & Responsiveness

| ID | Criterion | Verification Target | Verification Status |
| :--- | :--- | :--- | :---: |
| **AC-UI-01** | **Given** Low / Medium / High `risk_level`, **Then** KPI & Hero cards render Green (`--green`), Amber (`--amber`), Red (`--danger`), and `scoreCustomer()` uses `0.25`/`0.50`. | `globals.css`, `page.jsx` | **PASS** |
| **AC-UI-02** | **Given** the workspace, **Then** operators can load real Telco accounts, toggle 30d behavioral telemetry sliders, simulate What-If interventions, score Batch CSV cohorts, inspect expanded Analytics + ROI threshold modeling, and retain `localStorage` History. | `page.jsx`, `globals.css` | **PASS (`next build` + code verified)** |
| **AC-UI-03** | **Given** `npm run build` in `churn-frontend`, **Then** self-hosted `next/font/local` builds offline with zero `next/font/google` network calls. | `layout.jsx`, `globals.css` | **PASS (`Compiled in 22.5s`)** |

---

## 4. CI/CD, Lint & Repo Hygiene

| ID | Criterion | Verification Target | Verification Status |
| :--- | :--- | :--- | :---: |
| **AC-OPS-01** | **Given** `churn-backend`, **When** `flake8 --max-complexity=10 --max-line-length=127` and `uv pip compile --universal requirements.txt --python-version 3.12` run, **Then** `0` lint issues and cross-platform resolution succeeds. | `.github/workflows/backend-ci.yml`, `churn-backend/requirements.txt` | **PASS (`0` issues, `33` pkgs resolved)** |
| **AC-OPS-02** | **Given** `churn-backend/tests`, **When** unit & API tests execute, **Then** `12/12` assertions pass with `0` failures and `docs/` is tracked in Git. | `churn-backend/tests/`, `.gitignore` | **PASS (`12/12 OK`)** |
