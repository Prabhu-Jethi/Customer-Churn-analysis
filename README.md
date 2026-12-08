<div align="center">

# ChurnIQ — Customer Churn Prediction & Prescriptive Retention Platform

**Predict who will churn. Explain why with SHAP. Simulate retention ROI before customers leave.**

[![Live App](https://img.shields.io/badge/Live%20Demo-churniq--next.vercel.app-10b981?style=for-the-badge&logo=vercel)](https://churniq-next.vercel.app)
[![API Swagger](https://img.shields.io/badge/FastAPI%20Docs-churniq--server--fast-009688?style=for-the-badge&logo=fastapi)](https://churniq-server-fast.vercel.app/docs)
[![Main CI & Deploy](https://img.shields.io/github/actions/workflow/status/Prabhu-Jethi/Customer-Churn-analysis/ci-deploy-main.yml?branch=main&label=Main%20CI%20Gate&style=for-the-badge)](https://github.com/Prabhu-Jethi/Customer-Churn-analysis/actions/workflows/ci-deploy-main.yml)
[![Docker CI](https://img.shields.io/github/actions/workflow/status/Prabhu-Jethi/Customer-Churn-analysis/docker-ci.yml?branch=main&label=Docker%20CI&style=for-the-badge)](https://github.com/Prabhu-Jethi/Customer-Churn-analysis/actions/workflows/docker-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](./LICENSE)

[Live App](https://churniq-next.vercel.app) · [API Swagger UI](https://churniq-server-fast.vercel.app/docs) · [Use Cases & Walkthrough](./USE_CASE.md) · [Architecture](./docs/ARCHITECTURE.md) · [API Docs](./docs/API_DOCUMENTATION.md)

<br />

<img src="./docs/assets/churniq-hero.jpg" alt="ChurnIQ Hero Dashboard Overview" width="100%" />

</div>

---

## Why ChurnIQ?

Most churn ML projects stop at an offline Jupyter notebook score. Retention and Customer Success teams need an operational workflow that answers three questions in real time:

1. **Predict:** Which customer—or batch CSV cohort—is at risk of churning?
2. **Explain:** Which demographic, contract, or 30-day behavioral signals drove *this specific account's* score?
3. **Simulate & Act:** How much does churn probability drop—and how much annual revenue is saved—if we offer a contract upgrade, support bundle, auto-pay enrollment, or discount?

---

## Platform Highlights

| Capability | Description | Endpoint / Module |
| :--- | :--- | :--- |
| **Real-Time Risk Scoring** | Predicts churn probability and classifies accounts into **Low (`< 25%`)**, **Medium (`25% – 49.9%`)**, and **High (`>= 50%`)** risk tiers across 38 aligned features | [`POST /predict`](./docs/API_DOCUMENTATION.md) |
| **Local & Global SHAP XAI** | Exact per-customer `shap.TreeExplainer` attributions mapped to readable labels and wired into closed-loop action rules | [`prediction_services.py`](./churn-backend/services/prediction_services.py) |
| **30-Day Telemetry Overrides** | Optional live engagement overrides (`usage_change_30d`, `avg_login_count_30`, `support_tickets_count_30`) paired with smoothed tenure cohort estimation | [`schemas/prediction.py`](./churn-backend/schemas/prediction.py) |
| **What-If Retention Simulator** | Counterfactual offer simulator calculating before/after risk delta and annualized revenue saved | `POST /simulate` |
| **Batch CSV Cohort Scoring** | Vectorized scoring for up to `200` customers per request with Revenue-at-Risk sorting and CSV export | `POST /predict/batch` |
| **Telco Cohort Explorer & ROI** | Real Telco account loader, cohort churn breakdowns, global feature importances, and break-even ROI threshold calculator | `GET /customers`, `GET /analytics` |

---

## Product Showcase

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Three Intelligence Layers</strong><br />
      <sub>Predict from 30d engagement + profile data, explain with SHAP, and simulate retention ROI.</sub>
      <br /><br />
      <img src="./docs/assets/churniq-intelligence-layers.jpg" alt="ChurnIQ Three Intelligence Layers" width="100%" />
    </td>
    <td width="50%" valign="top">
      <strong>Interactive 4-Stage ML Pipeline Story</strong><br />
      <sub>Trace every decision from Customer Data → Random Forest → SHAP Analysis → Retention Action.</sub>
      <br /><br />
      <img src="./docs/assets/churniq-ml-workflow.png" alt="ChurnIQ 4-Step ML Pipeline" width="100%" />
    </td>
  </tr>
</table>

> See [`USE_CASE.md`](./USE_CASE.md) for concrete business scenarios (`UC-01`–`UC-05`), Mermaid sequence diagrams, and failure-recovery flows.

---

## System Architecture

```text
Customer Profile + Service Fields + Optional 30d Telemetry
        │
        ▼
FastAPI + Pydantic Validation (churn-backend/schemas/prediction.py)
        │
        ▼
Preprocessing & StandardScaler (38 aligned features)
        │
        ├──► RandomForestClassifier (model.pkl) ──► Risk Probability & Tier
        │
        └──► SHAP TreeExplainer ──────────────────► Top 5 Feature Drivers
                                                          │
                                                          ▼
                               Closed-Loop Retention & What-If Simulator
                                                          │
                                                          ▼
                       Next.js Interactive Workspace (churniq-next.vercel.app)
```

---

## API Surface

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Root status banner (`App is running`) |
| `GET`, `HEAD` | `/health` | Readiness & uptime probe (`{"status": "ok"}`) |
| `GET` | `/analytics` | Dataset churn breakdowns (contract, tenure, internet, payment), revenue at risk & global RF importances |
| `GET` | `/customers` | Curated/sampled list of real Telco customer accounts with 30-day behavioral snapshots |
| `GET` | `/customers/{customer_id}` | Full customer profile lookup by ID (`404` if not found) |
| `POST` | `/predict` | Single-customer churn prediction, top-5 SHAP attributions & closed-loop recommendations |
| `POST` | `/simulate` | Counterfactual What-If offer simulation (`risk_delta_pct` & `expected_annual_revenue_saved`) |
| `POST` | `/predict/batch` | Vectorized batch scoring (`1–200` accounts) sorted by churn probability & annual revenue at risk |

---

## Model Performance & Global Explainability

Trained on the **IBM Telco Customer Churn dataset (`7,043` customers)** enriched with simulated 90-day behavioral engagement telemetry (`churn-backend/simulation/customer_behavior.py` + `src/behavioral_features.py` → `master_training_data.csv`, `38` encoded features):

1. Clean `TotalCharges` and encode binary/ordinal & one-hot features.
2. Split `80/20` stratified (`random_state=42`, `n_test = 1,407`).
3. Apply **SMOTE** strictly on the training split to prevent data leakage.
4. Fit `StandardScaler` on resampled training data and benchmark candidate models (`churn-backend/training/train_churn_model.py`).

### Verified Test Benchmark (`n = 1,407`)

| Model | ROC-AUC | Recall (@ 0.50) | Precision (@ 0.50) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9193 | 0.7005 | 0.7892 | 0.7422 |
| **Random Forest (`models/model.pkl`)** | **0.9232** | **0.7032** | **0.8092** | **0.7525** |
| XGBoost | 0.9112 | 0.7059 | 0.7904 | 0.7458 |

> At the operational medium-risk screening cutoff (`probability >= 0.25`), the production Random Forest achieves **87.43% churn recall** (`0.5717` precision, `0.6913` F1).

<details>
<summary><strong>View Global SHAP Feature Importance Beeswarm Plot</strong></summary>
<br />
<div align="center">
  <img src="./shap_summary.png" alt="Global SHAP Summary Beeswarm Plot" width="760" />
</div>
</details>

---

## Documentation Suite

| Document | Scope |
| :--- | :--- |
| [USE_CASE.md](./USE_CASE.md) | Visual walkthrough, core business use cases (`UC-01`–`UC-05`), Mermaid diagrams & recovery states |
| [TECH_STACK.md](./TECH_STACK.md) | Exact framework, ML, container & CI tooling versions |
| [docs/PRD.md](./docs/PRD.md) | Product requirements, target personas, functional specs & KPIs |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Runtime architecture, offline ML pipeline & architectural trade-offs |
| [docs/DATABASE_SCHEMA.md](./docs/DATABASE_SCHEMA.md) | CSV schemas, 38-feature matrix & target PostgreSQL ER model |
| [docs/API_DOCUMENTATION.md](./docs/API_DOCUMENTATION.md) | Request/response schemas, validation bounds & cURL examples |
| [docs/DESIGN.md](./docs/DESIGN.md) | Dark-mode design tokens, typography (`next/font/local`) & responsive UI specs |
| [docs/TASKS.md](./docs/TASKS.md) | Completed V2 implementation plan & Phase 3 MLOps roadmap |
| [docs/ACCEPTANCE_CRITERIA.md](./docs/ACCEPTANCE_CRITERIA.md) | Verifiable Given/When/Then QA acceptance criteria |
| [.env.example](./.env.example) | Environment variable template for local development & Vercel |

---

## Repository Structure

```text
Customer-Churn-analysis/
├── .github/
│   ├── scripts/verify_docs.py          # Relative markdown & image link verification
│   └── workflows/
│       ├── ci-deploy-main.yml          # Main branch & PR pre-deploy test + Vercel gate
│       ├── backend-ci.yml              # Feature branch Python 3.12 + flake8 + tests
│       ├── frontend-ci.yml             # Feature branch Node 20 + Next.js build check
│       └── docker-ci.yml               # Multi-service Docker build verification
├── churn-backend/
│   ├── data/                           # Telco CSV, behavioral logs & master_training_data.csv
│   ├── models/                         # model.pkl, scaler.pkl, feature_columns.pkl
│   ├── schemas/prediction.py           # Pydantic v2 schemas (CustomerData, Simulation, Batch)
│   ├── services/
│   │   ├── feature_service.py          # Cached Telco cohort lookup & dataset joiner
│   │   ├── prediction_services.py      # Inference, behavioral overrides & SHAP TreeExplainer
│   │   └── recommendation_service.py   # Closed-loop SHAP driver retention playbook
│   ├── simulation/customer_behavior.py # 90-day engagement log simulator
│   ├── src/
│   │   ├── behavioral_features.py      # 30d / 90d rolling feature aggregations
│   │   └── preprocessing.py            # Deterministic 38-feature alignment pipeline
│   ├── tests/
│   │   ├── smoke_integration.py        # Live Next.js + FastAPI HTTP E2E smoke test
│   │   ├── test_api.py                 # ASGI endpoint & simulation test suite
│   │   └── test_preprocessing.py       # Feature encoding & SHAP label contract tests
│   ├── training/train_churn_model.py   # Multi-model training & benchmark script
│   ├── Dockerfile
│   ├── main.py                         # FastAPI server entrypoint
│   ├── requirements.txt                # Minimal cross-platform runtime dependencies
│   ├── requirements-train.txt          # Offline training & plotting dependencies
│   └── vercel.json                     # @vercel/python serverless routing
├── churn-frontend/
│   ├── src/app/
│   │   ├── fonts/                      # Self-hosted DM Sans & Manrope .woff2 fonts
│   │   ├── globals.css                 # Design tokens & responsive layout styles
│   │   ├── layout.jsx                  # next/font/local & Vercel Analytics
│   │   └── page.jsx                    # Interactive workspace (Predict, Batch CSV, Analytics, XAI)
│   ├── index/                          # Legacy static HTML/CSS/JS prototype
│   ├── Dockerfile
│   ├── next.config.js
│   └── package.json
├── docs/
│   ├── assets/                         # UI showcase screenshots for documentation
│   ├── ACCEPTANCE_CRITERIA.md
│   ├── API_DOCUMENTATION.md
│   ├── ARCHITECTURE.md
│   ├── DATABASE_SCHEMA.md
│   ├── DESIGN.md
│   ├── PRD.md
│   └── TASKS.md
├── apps/app.py                         # Legacy Streamlit prototype
├── notebooks/                          # EDA.ipynb & model.ipynb
├── README.md
├── TECH_STACK.md
├── USE_CASE.md
├── shap_summary.png
├── .env.example
└── LICENSE
```

---

## Quick Start

### 1. Configure Frontend Environment
Copy `.env.example` into `churn-frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 2. Run Backend API (`churn-backend`)

```bash
cd churn-backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

- **API Root:** `http://localhost:8000`
- **Swagger UI:** `http://localhost:8000/docs`

### 3. Run Frontend Web App (`churn-frontend`)

```bash
cd churn-frontend
npm install
npm run dev
```

- **Dashboard:** `http://localhost:3000`

### 4. Run With Docker

```bash
# Backend container
cd churn-backend
docker build -t churn-backend .
docker run -d -p 8000:8000 --name churniq-api churn-backend

# Frontend container
cd ../churn-frontend
docker build --build-arg NEXT_PUBLIC_API_URL=http://localhost:8000 -t churn-frontend .
docker run -d -p 3000:3000 --name churniq-web churn-frontend
```

---

## Verification & Quality Checks

```bash
# Backend lint & complexity gate
flake8 churn-backend --count --max-complexity=10 --max-line-length=127 --statistics

# Backend unit & API tests
python -m unittest discover -s churn-backend/tests -v

# Docs relative link & image asset integrity check
python .github/scripts/verify_docs.py

# Frontend production build
npm --prefix churn-frontend run build
```

### CI/CD Pre-Deploy Quality Gate (`main`)
Every commit, merge, or Pull Request targeting `main` automatically runs [ci-deploy-main.yml](./.github/workflows/ci-deploy-main.yml) before Preview or Production promotion:

1. **`backend-tests`:** Verifies `uv pip compile --universal`, strict `flake8` lint + complexity gates, and all `pytest` unit/ASGI tests.
2. **`frontend-build`:** Installs packages via `npm ci` and verifies `next build`.
3. **`docs-integrity`:** Confirms zero broken relative markdown or screenshot paths across documentation.
4. **`integration-smoke`:** Boots live `uvicorn` (`:8000`) + `next start` (`:3000`) and executes `churn-backend/tests/smoke_integration.py` across SSR HTML, CORS, `/health`, `/analytics`, `/customers`, `/predict`, `/simulate`, and `/predict/batch`.
5. **`deploy-preview` / `deploy-production`:** Runs strictly `needs: [backend-tests, frontend-build, docs-integrity, integration-smoke]`. Add `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_BACKEND_PROJECT_ID`, and `VERCEL_FRONTEND_PROJECT_ID` (or deploy hooks) in GitHub Secrets and disable un-gated Vercel Git auto-deploys to make GitHub Actions the sole deployment gate.

---

## Dataset & License

- **Dataset:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`7,043` customers, `26.54%` baseline churn rate).
- **License:** MIT — see [LICENSE](./LICENSE).

---

<div align="center">
  Built by <a href="https://github.com/Prabhu-Jethi"><strong>Prabhu-Jethi</strong></a> ·
  <a href="https://linkedin.com/in/prabhu-jethi">LinkedIn</a> ·
  <a href="mailto:prabhujethi9@gmail.com">prabhujethi9@gmail.com</a>
</div>
