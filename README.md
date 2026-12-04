# ChurnIQ — Customer Churn Prediction & Retention Intelligence Platform

> An end-to-end, explainable customer churn intelligence platform that predicts customer churn probability, surfaces per-customer SHAP feature attributions, and converts risk signals into actionable retention recommendations.

**Live Frontend (Vercel):** [https://churniq-next.vercel.app](https://churniq-next.vercel.app)  
**Live Backend API (FastAPI on Vercel):** [https://churniq-server-fast.vercel.app](https://churniq-server-fast.vercel.app)

---

## Documentation Suite

Production engineering, product, schema, and UX documentation lives in [`docs/`](./docs):

| Document | Purpose |
| :--- | :--- |
| [PRD.md](./docs/PRD.md) | Product requirements, target personas, functional specs, and KPIs |
| [ARCHITECTURE.md](./docs/ARCHITECTURE.md) | System architecture, offline ML pipeline, CI/CD, and known trade-offs |
| [TECH_STACK.md](./docs/TECH_STACK.md) | Exact frameworks, ML libraries, infrastructure, and container versions |
| [DATABASE_SCHEMA.md](./docs/DATABASE_SCHEMA.md) | CSV dataset schemas, 38-feature ML schema, and target PostgreSQL ER model |
| [API_DOCUMENTATION.md](./docs/API_DOCUMENTATION.md) | FastAPI `/`, `/health`, and `/predict` contracts, thresholds, and examples |
| [DESIGN.md](./docs/DESIGN.md) | Dark-mode UI tokens, typography, component specs, and responsive rules |
| [USER_FLOWS.md](./docs/USER_FLOWS.md) | Sequence diagrams, interactive flows, and error/cold-start states |
| [TASKS.md](./docs/TASKS.md) | Engineering backlog (P0 fixes, testing, bundle optimization, MLOps roadmap) |
| [ACCEPTANCE_CRITERIA.md](./docs/ACCEPTANCE_CRITERIA.md) | Verifiable QA acceptance criteria with live audit status |
| [.env.example](./.env.example) | Environment variable template for local development and Vercel deployment |

---

## Why ChurnIQ?

Most churn ML projects stop at an offline notebook score. Retention teams need three answers in real time:

1. **Predict:** Which customer (or CSV cohort) is at risk of churning?
2. **Explain:** Which demographic, contract, or 30-day behavioral features drove *this individual customer's* risk score?
3. **Simulate & Act:** What happens to churn risk and annual revenue saved if we offer a contract upgrade, support bundle, or discount?

```text
Customer Profile + Service Data (19 API fields)
        │
        ▼
Preprocessing & StandardScaler (38 aligned features)
        │
        ▼
RandomForestClassifier (scikit-learn) ──► Risk Tier (Low / Medium / High)
        │
        ▼
SHAP TreeExplainer ──────────────────────► Top 5 Feature Drivers
        │
        ▼
Retention Engine ────────────────────────► Prioritized Action Playbook
        │
        ▼
Next.js Interactive Dashboard (churniq-next.vercel.app)
```

---

## Model Performance & Training Pipeline

The model is trained on the **IBM Telco Customer Churn dataset (7,043 customers)** enriched with simulated 90-day behavioral engagement telemetry (`churn-backend/simulation/customer_behavior.py` + `src/behavioral_features.py` -> `master_training_data.csv`, 38 encoded features after dummy expansion):

1. Clean `TotalCharges`, encode binary/ordinal & one-hot features.
2. Perform an `80/20` train/test split (`random_state=42`, `n_test=1,407`).
3. Apply **SMOTE** strictly on the training set (preventing synthetic data leakage).
4. Fit `StandardScaler` on resampled training data and transform the test set.
5. Benchmark `LogisticRegression`, `RandomForestClassifier`, and `XGBClassifier` (`churn-backend/training/train_churn_model.py`).

### Verified Benchmark (`churn-backend/data/master_training_data.csv`, Test Set `n = 1,407`)

| Model | ROC-AUC | Churn Recall (@ 0.50) | Churn Precision (@ 0.50) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9193 | 0.7005 | 0.7892 | 0.7422 |
| **Random Forest (Production `model.pkl`)** | **0.9232** | **0.7032** | **0.8092** | **0.7525** |
| XGBoost | 0.9112 | 0.7059 | 0.7904 | 0.7458 |

> At the operational medium-risk screening boundary (`probability >= 0.25`), the production Random Forest achieves **87.43% churn recall** (`0.5717` precision, `0.6913` F1).

### API Risk Classification Thresholds (`churn-backend/main.py`)
- **Low Risk (Green):** `probability < 0.25`
- **Medium Risk (Amber):** `0.25 <= probability < 0.50`
- **High Risk (Red):** `probability >= 0.50` (`Critical` priority escalation at `>= 0.60`)

---

## Project Structure

```text
Customer-Churn-analysis/
├── .github/workflows/
│   ├── backend-ci.yml                  # Python 3.12 + flake8 CI
│   ├── frontend-ci.yml                 # Node 20 + Next.js build CI
│   └── docker-ci.yml                   # Multi-service Docker build checks
├── churn-backend/
│   ├── data/                           # Telco CSV, behavioral logs & master_training_data.csv
│   ├── models/                         # model.pkl, scaler.pkl, feature_columns.pkl
│   ├── schemas/prediction.py           # Pydantic CustomerData request schema
│   ├── services/
│   │   ├── feature_service.py          # Merges Telco + behavioral CSVs
│   │   ├── prediction_services.py      # Inference + SHAP TreeExplainer formatting
│   │   └── recommendation_service.py   # Rule-based retention recommendation engine
│   ├── simulation/customer_behavior.py # 90-day engagement log simulator
│   ├── src/
│   │   ├── behavioral_features.py      # 30d / 90d rolling feature aggregations
│   │   └── preprocessing.py            # Deterministic 38-feature inference pipeline
│   ├── training/train_churn_model.py   # Model comparison & artifact export
│   ├── Dockerfile
│   ├── main.py                         # FastAPI server (/, /health, /analytics, /customers, /predict, /simulate, /predict/batch)
│   ├── requirements.txt
│   └── vercel.json                     # @vercel/python serverless routing
├── churn-frontend/
│   ├── src/app/
│   │   ├── fonts/                      # Self-hosted DM Sans & Manrope variable .woff2 fonts
│   │   ├── globals.css                 # Design tokens & responsive styles
│   │   ├── layout.jsx                  # next/font/local + Vercel Analytics
│   │   └── page.jsx                    # Interactive dashboard & workspace
│   ├── index/                          # Legacy static HTML/CSS/JS prototype
│   ├── .env.example
│   ├── Dockerfile
│   ├── next.config.js
│   └── package.json
├── docs/                               # Production engineering & product documentation
├── apps/app.py                         # Legacy Streamlit prototype
├── notebooks/                          # EDA.ipynb & model.ipynb
├── .env.example
├── LICENSE
└── README.md
```

---

## Tech Stack Summary

- **Frontend:** Next.js 16.3, React 19, Vanilla CSS, `next/font/local`, `@vercel/analytics`
- **Backend API:** Python 3.12, FastAPI, Pydantic, Uvicorn
- **Machine Learning & XAI:** `scikit-learn` (`RandomForestClassifier`, `StandardScaler`), `imbalanced-learn` (`SMOTE`), `SHAP` (`TreeExplainer`), `pandas`, `NumPy`, `joblib`, `XGBoost`
- **DevOps & Hosting:** Vercel (Frontend + `@vercel/python` Backend), Docker, GitHub Actions

---

## Running Locally

### 1. Environment Setup
Copy `.env.example` values into `churn-frontend/.env.local`:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 2. Backend (`churn-backend`)
```bash
cd churn-backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
- API Root: `http://localhost:8000`
- Interactive Swagger Docs: `http://localhost:8000/docs`

### 3. Frontend (`churn-frontend`)
```bash
cd churn-frontend
npm install
npm run dev
```
- Web App: `http://localhost:3000`

---

## Running with Docker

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

## Dataset & License

- **Dataset:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`7,043` customers, `26.54%` baseline churn rate).
- **License:** MIT — see [LICENSE](./LICENSE).

---

## Author

**Prabhu-Jethi**
- GitHub: [github.com/Prabhu-Jethi](https://github.com/Prabhu-Jethi)
- LinkedIn: [linkedin.com/in/prabhu-jethi](https://linkedin.com/in/prabhu-jethi)
- Email: `prabhujethi9@gmail.com`
