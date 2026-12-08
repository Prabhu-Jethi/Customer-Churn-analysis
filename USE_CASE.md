# Use Cases & Product Walkthrough — ChurnIQ

> **Live Application:** [churniq-next.vercel.app](https://churniq-next.vercel.app) · **API Swagger:** [churniq-server-fast.vercel.app/docs](https://churniq-server-fast.vercel.app/docs)  
> [← Back to README](./README.md) · [PRD](./docs/PRD.md) · [Architecture](./docs/ARCHITECTURE.md) · [API Docs](./docs/API_DOCUMENTATION.md) · [Tech Stack](./TECH_STACK.md)

This document details **ChurnIQ's business use cases**, **visual platform walkthrough**, **interactive workspace flows**, and **error-recovery states** across prediction, SHAP explainability, counterfactual simulation, and batch cohort scoring.

---

## 1. Visual Product Walkthrough

### 1.1 Hero Risk Preview & Benchmark Credibility
ChurnIQ opens with an interactive preview of live risk scoring alongside verified model benchmarks (`0.92` ROC-AUC, `87.4%` churn recall at the `0.25` medium-risk threshold, and `7,043` analyzed Telco accounts). The orbital preview card surfaces the active prediction tier, model engine, and primary risk driver (`Contract`) immediately above the fold.



https://github.com/user-attachments/assets/c072330e-b808-45a6-b7e4-02b862cbe2d9


---

### 1.2 Three Intelligence Layers (*Predict → Explain → Simulate & Act*)
To bridge offline ML models and daily Customer Success workflows, ChurnIQ structures retention intelligence into three composable layers backed by a `92.3%` ROC-AUC Random Forest classifier:

1. **01 · Predict:** Scores churn risk using 19 customer profile/service fields plus optional 30-day behavioral engagement telemetry.
2. **02 · Explain:** Computes exact per-customer feature attributions via `shap.TreeExplainer` so analysts know *why* a probability shifted.
3. **03 · Simulate & Act:** Evaluates counterfactual retention offers and prioritizes driver-led actions with annualized revenue saved.

![ChurnIQ Three Intelligence Layers](./docs/assets/churniq-intelligence-layers.jpg)

---

### 1.3 Interactive 4-Step ML Pipeline Story
Before entering the workbench, operators can inspect every stage of the pipeline (`01 Customer data` → `02 ML prediction` → `03 SHAP analysis` → `04 Retention action`) to trace how raw subscription attributes and behavioral signals become ranked retention actions.

![ChurnIQ End-to-End ML Workflow](./docs/assets/churniq-ml-workflow.png)

---

## 2. Core Business Use Cases

| ID | Use Case | Target Persona | Endpoints Used | Verified Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **UC-01** | **Single-Account Risk Triage & 30d Telemetry Override** | Customer Success Manager | `GET /customers`, `GET /customers/{id}`, `POST /predict` | Loads any real Telco profile or customizes tenure, charges, contract, services, and optional 30d engagement overrides (`usage_change_30d`, `avg_login_count_30`, `support_tickets_count_30`) to return churn probability, tier, top-5 SHAP drivers, and closed-loop recommendations. |
| **UC-02** | **Counterfactual What-If Offer Simulation** | Retention Strategist | `POST /simulate` | Tests contract upgrades (*One year*, *Two year*), *Tech Support*, *Online Security*, *Auto-Pay*, and loyalty discounts (`0%–20%`) to calculate exact before/after risk delta and `expected_annual_revenue_saved`. |
| **UC-03** | **Batch Cohort Scoring & Priority Triage** | Revenue Operations | `POST /predict/batch` | Accepts custom Telco CSV uploads (up to `200` customers) or a 10-customer sample cohort, returns cohort counts (`high`/`medium`/`low`), total annual revenue at risk, and exports `churniq-scored-cohort.csv`. |
| **UC-04** | **Cohort Analytics & Break-Even ROI Policy** | Data / Revenue Analyst | `GET /analytics` | Displays churn rates by contract, tenure band, internet service, and payment method, global Random Forest feature importances, total revenue at risk, and interactive break-even cutoff (`offerCost / customerLtv`). |
| **UC-05** | **Persistent Session Audit Trail** | Operations Lead | Browser `localStorage` | Persists timestamped `/predict` assessments (`churniq_history_v2`) across reloads with instant Reset / Clear history controls and zero server PII storage. |

---

## 3. End-to-End User Flows

### 3.1 Landing & Discovery Flow

```mermaid
flowchart TD
    A["Land on ChurnIQ (churniq-next.vercel.app)"] --> B["Inspect Hero Risk Preview & Verified Model KPIs"]
    B --> C{"Operator Navigation"}
    C -->|"Explore the platform / Launch platform"| D["Scroll to Interactive Workspace (#preview)"]
    C -->|"See how it works"| E["Scroll to 4-Stage Pipeline (#workflow)"]
    C -->|"Explore analytics"| F["Switch to Analytics Tab & Scroll to #preview"]
```

---

### 3.2 Live Scoring & Counterfactual Simulation Sequence

1. **Profile Selection or Customization (`Overview` / `Predict churn`):**
   - Operator either picks a real Telco account via the **Telco cohort** dropdown (`GET /customers?limit=15`), clicks a quick persona preset (*High-risk newcomer*, *Mid-risk switcher*, *Loyal two-year*), or adjusts **Tenure** (`1–72` mo), **Monthly charges** (`$20–$120`), **Contract**, **Internet service**, **Tech support**, **Online security**, and **Payment method**.
   - Optionally clicks **Edit Behavioral Signals** to override `usage_change_30d`, `avg_login_count_30`, and `support_tickets_count_30`.
   - Any input edit clears stale `apiPrediction` and shows an instant client-side preview score (`scoreCustomer()`).
2. **Live Inference (`POST /predict`):**
   - Clicking **`Run prediction →`** sends the profile payload to FastAPI, updates the color-coded Risk KPI (`Low < 25%`, `Medium 25%–49.9%`, `High >= 50%`), renders the top 5 SHAP impact bars, opens the prioritized retention recommendation modal, and logs the entry to `History`.
3. **Counterfactual Offer Testing (`POST /simulate`):**
   - Operator selects candidate retention levers inside the inline **What-If Retention Simulator** and clicks **`Simulate offer ROI →`** to inspect baseline risk, post-offer risk, risk-point delta, and annualized revenue saved.
4. **Reset:** Clicking **`Reset`** restores defaults (`tenure=40`, `charges=65`, `contract="monthly"`), clears custom telemetry overrides and stale predictions, and returns to `overview`.

```mermaid
sequenceDiagram
    actor Operator
    participant UI as "Next.js UI (page.jsx)"
    participant API as "FastAPI Service"
    participant ML as "RandomForest + SHAP + Rules"

    Operator->>UI: Load Telco customer or adjust controls (+ optional 30d telemetry)
    UI->>UI: Clear stale score, preview client heuristic
    Operator->>UI: Click "Run prediction"
    UI->>API: POST /predict (CustomerData payload)
    API->>ML: Preprocess (38 cols) -> predict_proba -> TreeExplainer -> Actions
    ML-->>API: probability, risk_level, top 5 drivers, recommendations
    API-->>UI: 200 OK JSON
    UI->>UI: Update Risk KPI, Hero Card, SHAP Bars, localStorage History
    Operator->>UI: Configure offer toggles & click "Simulate offer ROI"
    UI->>API: POST /simulate (customer + interventions)
    API-->>UI: 200 OK (baseline, simulated, risk_delta_pct, annual saved)
```

---

## 4. Workspace Tab Architecture

| Sidebar Tab | Core Functionality | Data Source |
| :--- | :--- | :--- |
| **Overview** | Real Telco account loader, persona presets, customer/service + 30d behavioral controls, 4 KPI cards, Top-5 SHAP bar chart, driver-led retention modal trigger, inline What-If simulator | `GET /customers`, `POST /predict`, `POST /simulate` |
| **Predict churn** | Focused live-scoring workbench with interactive controls and inline What-If offer simulator | `POST /predict`, `POST /simulate` |
| **Batch CSV** | Sample 10-account runner, browser CSV parser (up to `200` rows), risk-sorted Revenue-at-Risk table, CSV download (`churniq-scored-cohort.csv`) | `POST /predict/batch` |
| **Analytics** | Dataset-wide (`7,043` rows) churn breakdown by contract, tenure band, internet service, payment method, global RF drivers, monthly/annual revenue at risk, and Cost-Benefit ROI threshold optimizer | `GET /analytics` |
| **Explainability** | Detailed signed SHAP contributions (`display_name` + exact impact direction) for the active prediction | `POST /predict` |
| **History** | Session assessment log persisted in `localStorage` (`churniq_history_v2`) with clear control | Client `localStorage` |

---

## 5. Failure Handling, Cold Starts & Empty States

- **Serverless Cold Start Protection:** `isPredicting`, `isSimulating`, and `isBatchRunning` disable action buttons during in-flight requests so duplicate POST calls cannot race.
- **Network / CORS / HTTP `>= 400` Recovery:** API failures set `predictionError`, display an inline banner (`role="alert"`) with **Retry** / **Dismiss** controls, surface a toast message, and restore controls cleanly in `finally`.
- **Empty & Unscored States:** Before running a live prediction or batch job, `.shap-box`, `Explainability`, and `History` display clear next-step guidance instead of broken charts or empty tables.
