# Technology Stack — ChurnIQ

This document catalogs all frameworks, libraries, infrastructure, and tooling verified in `churn-frontend/package.json`, `churn-backend/requirements.txt`, `Dockerfiles`, and `.github/workflows/`.

---

## 1. Frontend Stack (`churn-frontend`)

| Layer | Technology & Version | Purpose |
| :--- | :--- | :--- |
| **Framework** | Next.js `^16.3.0` (App Router + Turbopack) | Static prerendering, routing, build-time font & env optimization |
| **UI Library** | React `^19.1.0`, React DOM `^19.1.0` | Component state (`useState`, `useMemo`) for interactive prediction workspace |
| **Typography** | `next/font/local` (`DM Sans`, `Manrope` `.woff2`) | Zero-layout-shift self-hosted local variable fonts via CSS variables (offline/CI safe) |
| **Styling** | Custom CSS (`src/app/globals.css`) | Zero-runtime CSS variables, glassmorphism cards, CSS grid/flexbox responsive layout |
| **Observability** | `@vercel/analytics` `^2.0.1` | Production pageview & web vitals telemetry |
| **Node Runtime** | Node.js `20` (`node:20-alpine` in Docker & CI) | Build and container runtime |

---

## 2. Backend & ML Serving Stack (`churn-backend`)

| Layer | Technology & Version | Purpose |
| :--- | :--- | :--- |
| **Language Runtime** | Python `3.12` (`python:3.12-slim` in Docker) | Core backend & ML runtime |
| **Web Framework** | FastAPI `0.141.1` / Starlette `1.5.0` | High-performance REST API, automatic OpenAPI/Swagger (`/docs`), CORS middleware |
| **Validation** | Pydantic `2.13.4` (`pydantic_core 2.46.4`) | Request payload schema validation (`CustomerData`) |
| **ASGI Server** | Uvicorn `0.52.1` | Production HTTP serving in Docker & local dev |
| **ML Inference** | `scikit-learn 1.9.0`, `joblib 1.5.3` | Serves trained `RandomForestClassifier` (`model.pkl`) & `StandardScaler` (`scaler.pkl`) |
| **Explainability** | `shap 0.52.0` (`numba 0.66.0`, `scipy 1.18.0`) | Exact `TreeExplainer` feature attribution per prediction |
| **Data Processing** | `pandas 3.0.5`, `numpy 2.4.6` | Feature matrix alignment, type coercion, encoding |

---

## 3. Offline ML Training & Experimentation Stack

| Tool / Library | Version | Purpose |
| :--- | :--- | :--- |
| **Class Balancing** | `imbalanced-learn 0.14.2` (`SMOTE`) | Oversamples minority churn class (`26.5%` -> `50%`) strictly on training split |
| **Candidate Models** | `XGBoost 3.4.0`, `RandomForestClassifier`, `LogisticRegression` | Multi-model benchmark in `training/train_churn_model.py` |
| **Visualization / Notebooks** | `matplotlib 3.11.1`, `seaborn 0.13.2`, Jupyter (`EDA.ipynb`, `model.ipynb`) | Exploratory analysis, SHAP global summary plots (`shap_summary.png`) |

> **Dependency Separation & Cross-Platform Locking:** `churn-backend/requirements.txt` pins only the 8 direct runtime packages (`fastapi`, `uvicorn`, `pydantic`, `scikit-learn`, `joblib`, `pandas`, `numpy`, `shap`) without freezing platform-specific transitive packages (`llvmlite`, `numba`, `colorama`), allowing Vercel's `uv lock` universal resolver to resolve OS/architecture markers cleanly across Linux `x86_64` and macOS `darwin`. Offline training/plotting packages (`xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`) live separately in `churn-backend/requirements-train.txt`.

---

## 4. Infrastructure, Containers & CI/CD

| Component | Technology | Configuration File |
| :--- | :--- | :--- |
| **Frontend Hosting** | Vercel (Static/Edge) | Automatic Next.js integration (`churniq-next.vercel.app`) |
| **Backend Hosting** | Vercel Python Serverless (`@vercel/python`) | `churn-backend/vercel.json`, `.vercelignore` (`churniq-server-fast.vercel.app`) |
| **Containerization** | Docker (`node:20-alpine`, `python:3.12-slim`) | `churn-frontend/Dockerfile`, `churn-backend/Dockerfile` |
| **CI Pipelines** | GitHub Actions | `.github/workflows/frontend-ci.yml`, `backend-ci.yml`, `docker-ci.yml` |
| **Dev Environment** | VS Code Dev Containers | `.devcontainer/devcontainer.json` (Python 3.12 + Node 20, ports `3000` & `8000`) |
| **Code Linting & Tests** | `flake8`, `pytest` / `unittest` | Configured in `.github/workflows/backend-ci.yml` |

---

## 5. Legacy / Transitional Artifacts

- `apps/app.py`: Early Streamlit UI kept in the repository root for historical reference; replaced by the Next.js + FastAPI stack (`requirements.txt` at root preserves notebook/Streamlit compatibility).
- `churn-frontend/index/`: Original standalone HTML/CSS/JS prototype retained for historical reference.
