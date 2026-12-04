# Product Requirements Document (PRD) — ChurnIQ

> **Product:** ChurnIQ — Customer Retention Intelligence Platform  
> **Repository:** `Prabhu-Jethi/Customer-Churn-analysis`  
> **Status:** Live MVP (Production Frontend & Serverless API on Vercel)  
> **Live Application:** [https://churniq-next.vercel.app](https://churniq-next.vercel.app)

---

## 1. Executive Summary

Customer churn erodes recurring subscription revenue faster than new acquisition can replace it. Most churn ML repositories stop at an offline Jupyter notebook that outputs an opaque probability score. **ChurnIQ** closes the gap between model output and business execution by combining:

1. **Predict** — Real-time churn probability scoring via a serialized Random Forest classifier (`scikit-learn`) served over FastAPI.
2. **Explain** — Per-customer feature attribution using `shap.TreeExplainer` so analysts understand *why* a customer is flagged.
3. **Act** — Rule-driven retention recommendations prioritized by risk tier and customer signals (contract, tenure, charges, support, engagement).

---

## 2. Problem Statement & Opportunity

Subscription and telecom teams face three recurring operational bottlenecks:

- **Delayed detection:** Retention teams often engage customers only after cancellation intent is irreversible.
- **Black-box ML scores:** A raw number (e.g., `0.48`) without feature context gives customer success teams no concrete lever to pull.
- **Disconnected workflows:** Offline notebooks cannot be used by non-technical operators during live account reviews.

ChurnIQ addresses these gaps by exposing an interactive, web-based risk workspace backed by a documented REST API.

---

## 3. Target Users & Personas

| Persona | Primary Goal | Key Workflows in ChurnIQ |
| :--- | :--- | :--- |
| **Customer Success / Retention Manager** | Identify at-risk accounts and choose the right retention offer | Adjust tenure/charges/contract sliders, inspect risk tier, view action modal |
| **Revenue / Data Analyst** | Understand macro churn concentration and local prediction drivers | Review contract-level churn breakdown, inspect top 5 SHAP feature impacts |
| **ML / Backend Engineer** | Serve reliable, reproducible inference and monitor model quality | Call `POST /predict`, inspect `/health`, run CI checks and training pipeline |

---

## 4. Scope & Product Capabilities

### 4.1 In-Scope (Current + Planned V2 Release)
- **Interactive Marketing & Intelligence Landing Page:** Hero risk preview, 3-layer intelligence overview (`Predict`, `Explain`, `Act`), and interactive 4-step ML pipeline explorer.
- **Interactive Prediction Workspace (`churn-frontend`):** Real-time client preview while adjusting profile, service, and optional 30d behavioral telemetry sliders, plus 1-click real Telco customer cohort loading (`GET /customers`) and live scoring (`POST /predict`).
- **What-If Retention Simulator (`POST /simulate`):** Counterfactual offer testing (*Contract upgrade*, *Tech support*, *Online security*, *Auto-pay*, *Discount %*) returning risk probability delta and annualized expected revenue saved.
- **Batch Cohort Scoring (`POST /predict/batch`):** Vectorized multi-customer scoring (up to `200` accounts per batch) with ranked Revenue-at-Risk table and CSV export.
- **Explainability & Cohort Analytics:** Top 5 local SHAP feature attributions wired into closed-loop recommendations (`recommendation_service.py`), plus global RF importances, tenure/internet/payment churn breakdowns, and interactive ROI threshold modeling (`GET /analytics`).
- **Health & Monitoring Endpoints:** `GET /` and `GET /health` for uptime checks.

### 4.2 Explicitly Out-of-Scope (Deferred Beyond V2)
- Multi-tenant authentication & RBAC.
- External relational OLTP database persistence (currently stateless CSV/in-memory backend + browser `localStorage` session history).
- Uplift modeling & contextual bandits (explicitly deferred from scope).
- Automated CRM webhook triggers.

---

## 5. Functional Requirements

| ID | Requirement | Source Implementation |
| :--- | :--- | :--- |
| **FR-01** | Accept 19 customer profile & service fields matching the Telco schema and return churn prediction, probability, percentage, risk level, SHAP drivers, and recommendations. | `churn-backend/schemas/prediction.py`, `churn-backend/main.py` (`POST /predict`) |
| **FR-02** | Classify predictions into color-coded risk tiers: Low (`< 0.25`, Green), Medium (`0.25 – 0.4999`, Amber), High (`>= 0.50`, Red). | `churn-backend/main.py`, `churn-frontend/src/app/globals.css` |
| **FR-03** | Compute per-request SHAP values using `TreeExplainer`, map internal column names to human-readable labels, and return top 5 by `abs(impact)`. | `churn-backend/services/prediction_services.py` (`format_shap_feature`) |
| **FR-04** | Generate actionable retention recommendations conditioned on probability tier, contract type, tech support, online security, payment method, tenure, charges, and behavioral metrics. | `churn-backend/services/recommendation_service.py` (`generate_recommendations`) |
| **FR-05** | Expose interactive UI controls for `tenure` (1–72 mo), `MonthlyCharges` ($20–$120), and `Contract` (`Month-to-month`, `One year`, `Two year`) plus recommendation detail modal and toast notifications. | `churn-frontend/src/app/page.jsx` |

---

## 6. Non-Functional Requirements

| Category | Target | Notes / Current Status |
| :--- | :--- | :--- |
| **Availability** | `99.9%` HTTP `200` on `/health` | Verified `200 OK` on Vercel production endpoints |
| **Inference Latency (Warm)** | `< 1.0 s` P95 for `POST /predict` | Measured `0.47s – 0.90s` warm on Vercel |
| **Cold Start Latency** | `< 3.0 s` target (currently `~6.3 s`) | Heavy import footprint (`shap`, `sklearn`, `model.pkl` 10 MB) on serverless cold start; optimization tracked in `TASKS.md` |
| **Security & CORS** | Strict allowlist CORS origins, HTTPS only, input validation | `CORSMiddleware` configured for localhost + `https://churniq-next.vercel.app`; strict enum validation recommended in `TASKS.md` |
| **Offline Model Quality** | Prioritize Recall + ROC-AUC on imbalanced dataset | Saved `RandomForestClassifier` achieves **0.9232 ROC-AUC**, **0.7525 F1**, **0.7032 Recall** at `0.50` (**0.8743 Recall** at `0.25` threshold) |

---

## 7. Success Metrics & KPIs

1. **ML Discrimination:** Maintain test-set **ROC-AUC >= 0.90** across retraining runs (currently `0.9232`).
2. **Churn Capture (Recall):** Capture `>= 85%` of churners at the operational screening threshold (`0.25` boundary currently yields `87.4%` recall).
3. **Explainability Coverage:** `100%` of `/predict` responses return non-empty, human-readable top-5 SHAP drivers.
4. **End-to-End Reliability:** Zero silent schema mismatches between training (`behavioral_features.py`) and online serving (`prediction_services.py`), enforced by unit tests in `churn-backend/tests/`.
