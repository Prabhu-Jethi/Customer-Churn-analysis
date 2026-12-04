# System Architecture — ChurnIQ

This document describes the runtime production architecture, offline ML training pipeline, repository layout, and engineering trade-offs of **ChurnIQ**.

---

## 1. High-Level Runtime Architecture

ChurnIQ follows a decoupled client-server architecture deployed as two independent Vercel projects:

- **Frontend (`churn-frontend`):** Next.js 16 App Router application (`https://churniq-next.vercel.app`) compiled to static assets with client-side interactive state (`page.jsx`) and Vercel Analytics (`layout.jsx`).
- **Backend (`churn-backend`):** FastAPI service (`https://churniq-server-fast.vercel.app`) deployed via `@vercel/python` (`vercel.json`), executing feature preprocessing, Random Forest inference, SHAP attribution, and rule-based retention planning on every request.

```mermaid
flowchart LR
    U["User Browser"] -->|"HTTPS GET /"| FE["Next.js Frontend\n(churniq-next.vercel.app)"]
    FE -->|"HTTPS POST /predict\nJSON (19 CustomerData fields)"| CORS["FastAPI + CORSMiddleware\n(churniq-server-fast.vercel.app)"]
    CORS --> VAL["Pydantic Schema Validation\n(schemas/prediction.py)"]
    VAL --> SVC["Prediction & Simulator Services\n(prediction_services.py · /predict · /simulate · /predict/batch)"]
    SVC --> PREP["Preprocessing & Scaling\n(src/preprocessing.py\nscaler.pkl + feature_columns.pkl)"]
    PREP --> RF["RandomForestClassifier\n(models/model.pkl · 38 features)"]
    PREP --> SHAP["shap.TreeExplainer\n(Top 5 Drivers)"]
    RF --> REC["Closed-Loop Recommendation Engine\n(services/recommendation_service.py)"]
    SHAP --> REC
    REC -->|"JSON Response\n(prob, risk_level, drivers, actions, ROI delta)"| FE
```

---

## 2. Offline Data & ML Training Pipeline

Training and data preparation live inside `churn-backend/` and run offline to emit serialized artifacts consumed at runtime:

```mermaid
flowchart TD
    RAW["churn-backend/data/WA_Fn-UseC_-Telco-Customer-Churn.csv\n(7,043 Telco profiles)"] --> SIM["simulation/customer_behavior.py\n(90-day synthetic engagement simulator)"]
    SIM --> LOGS["data/customer_logs.csv\n(~633,870 daily rows, 27.2 MB)"]
    LOGS --> BFE["src/behavioral_features.py\n(30d & 90d rolling aggregations)"]
    BFE --> BFCSV["data/behavioral_features.csv\n(12 behavioral features / customer)"]
    RAW --> MERGE["services/feature_service.py\n(Left join on customerID)"]
    BFCSV --> MERGE
    MERGE --> MASTER["data/master_training_data.csv\n(7,043 x 33 columns)"]
    MASTER --> TRAIN["training/train_churn_model.py\n(80/20 split -> SMOTE train -> StandardScaler -> LogReg/RF/XGB)"]
    TRAIN --> ART["Serialized Artifacts (churn-backend/models/)\nmodel.pkl · scaler.pkl · feature_columns.pkl"]
```

### Offline Model Benchmark (Reproduced on `master_training_data.csv`, 80/20 split, `random_state=42`)

| Model | ROC-AUC | Recall (Class 1 @ 0.50) | Precision (Class 1 @ 0.50) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9193 | 0.7005 | 0.7892 | 0.7422 |
| **Random Forest (Production `model.pkl`)** | **0.9232** | **0.7032** | **0.8092** | **0.7525** |
| XGBoost | 0.9112 | 0.7059 | 0.7904 | 0.7458 |

> At the operational medium-risk boundary (`probability >= 0.25`), the saved Random Forest captures **87.43% recall** (`0.5717` precision, `0.6913` F1).

---

## 3. Repository & Component Boundaries

| Directory / File | Responsibility |
| :--- | :--- |
| `churn-frontend/` | Production Next.js 16 UI (`src/app/page.jsx`, `layout.jsx`, `globals.css`), Docker build, Vercel static output |
| `churn-frontend/index/` | Legacy standalone HTML/CSS/JS prototype (retained for reference; superseded by `src/app/`) |
| `churn-backend/main.py` | FastAPI app entrypoint, CORS policy, `/`, `/health`, and `/predict` route handlers |
| `churn-backend/services/` | Inference orchestration (`prediction_services.py`), business rules (`recommendation_service.py`), dataset joiner (`feature_service.py`) |
| `churn-backend/src/` | Deterministic runtime preprocessing (`preprocessing.py`) & offline behavioral aggregation (`behavioral_features.py`) |
| `churn-backend/training/` | Model training & comparison script (`train_churn_model.py`) exporting `models/*.pkl` |
| `churn-backend/simulation/` | Synthetic 90-day engagement log generator (`customer_behavior.py`) |
| `apps/app.py` | Legacy Streamlit dashboard (`src/xgb_model.pkl` prototype; superseded by Next.js + FastAPI) |
| `.github/workflows/` | Automated CI pipelines (`backend-ci.yml`, `frontend-ci.yml`, `docker-ci.yml`) |

---

## 4. CI/CD & Deployment Architecture

1. **Continuous Integration (GitHub Actions):**
   - `frontend-ci.yml`: Runs on pushes/PRs touching `churn-frontend/**`; sets up Node 20, runs `npm ci` and `npm run build`.
   - `backend-ci.yml`: Runs on pushes/PRs touching `churn-backend/**`; sets up Python 3.12, installs `requirements.txt`, enforces fatal `flake8` syntax checks (`E9,F63,F7,F82`).
   - `docker-ci.yml`: Validates multi-service container builds for both `churn-backend/Dockerfile` and `churn-frontend/Dockerfile`.
2. **Continuous Deployment (Vercel):**
   - Frontend deploys statically via Next.js build pipeline (`churniq-next.vercel.app`) with `NEXT_PUBLIC_API_URL` injected at build time.
   - Backend deploys via `@vercel/python` serverless runtime configured in `churn-backend/vercel.json` (`churniq-server-fast.vercel.app`).

---

## 5. Known Architectural Gaps & Trade-offs

1. **Serverless Cold Starts:** Loading `model.pkl` (`10 MB`), `scikit-learn`, `pandas`, and initializing `shap.TreeExplainer` at module import time adds serverless cold-start latency (`~6.3s` observed prior to trimming `requirements.txt` / excluding `customer_logs.csv`). Warm inference averages `0.47s – 0.90s`.
2. **Stateless Execution:** No persistent database backs customer lookups or cross-session prediction history yet; `History` currently records assessments in browser session state (`churn-frontend/src/app/page.jsx`).
3. **Training-Time Synthetic Simulation:** Offline behavioral telemetry in `simulation/customer_behavior.py` correlates drop slopes with historical churn labels; replacing this with real event logs or calibrated label-agnostic telemetry is tracked for Phase 3 in [`docs/TASKS.md`](./TASKS.md).
