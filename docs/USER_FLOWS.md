# User Flows — ChurnIQ

This document traces the primary end-to-end user journeys in ChurnIQ, including happy-path API inference, sidebar workspace views, and error/degradation states.

---

## 1. Landing & Discovery Flow

```mermaid
flowchart TD
    A["Land on https://churniq-next.vercel.app"] --> B["Inspect Hero Risk Preview Card\n& Model Proof Strip"]
    B --> C{"User Action"}
    C -->|"Click 'Explore the platform' or 'Launch platform'"| D["Smooth scroll to #preview Workspace"]
    C -->|"Click 'See how it works'"| E["Smooth scroll to #workflow\nClick steps 01 -> 04 to inspect ML story"]
    C -->|"Click 'Explore analytics'"| F["Switch appTab='analytics' & scroll to #preview"]
```

---

## 2. Live Risk Prediction & Retention Flow (`Overview` Tab)

1. **Adjust Inputs:** User adjusts **Tenure** (`1–72` mo), **Monthly charges** (`$20–$120`), or **Contract** (`Month-to-month`, `One year`, `Two year`).
   - Any input change clears stale `apiPrediction` (`setApiPrediction(null)`) and immediately previews approximate client scoring via `scoreCustomer()`.
2. **Trigger Live Inference:** User clicks **`Run prediction →`**.
   - Button switches to disabled `"Predicting..."` state (`isPredicting=true`).
   - Frontend constructs the 19-field `CustomerData` payload via `buildCustomerPayload()` (`TotalCharges = tenure * MonthlyCharges`) and sends `POST ${NEXT_PUBLIC_API_URL}/predict`.
3. **Inspect Risk, SHAP & Action:**
   - Risk KPI card and Hero `.card-one` update dynamically with color coding (`low` green, `medium` amber, `high` red).
   - `.shap-box` renders the top 5 SHAP feature impacts returned by the Random Forest `TreeExplainer`.
   - User clicks **`View recommendation →`** to open the retention action modal, then clicks **`Continue`** to acknowledge (`toast: "Recommendation acknowledged."`).
4. **Reset:** Clicking **`Reset`** restores defaults (`tenure=65`, `charges=29`, `contract="monthly"`), clears `apiPrediction`, and returns to `overview`.

```mermaid
sequenceDiagram
    actor User
    participant UI as "Next.js UI (page.jsx)"
    participant API as "FastAPI (/predict)"
    participant ML as "RandomForest + SHAP"

    User->>UI: Drag Tenure / Charges / Contract controls
    UI->>UI: Clear apiPrediction, preview heuristic score
    User->>UI: Click "Run prediction"
    UI->>API: POST /predict (19 CustomerData fields)
    API->>ML: Preprocess -> predict_proba -> TreeExplainer
    ML-->>API: prob, risk_level, top 5 drivers, recommendations
    API-->>UI: 200 OK JSON
    UI->>UI: Update Risk KPI, Hero Card, SHAP bars, Toast
    User->>UI: Click "View recommendation"
    UI-->>User: Display modal with priority actions & probability
```

---

## 3. Sidebar Workspace Navigation Flow

| Sidebar Tab | Behavior | Notes |
| :--- | :--- | :--- |
| **Overview** | Persona presets, real Telco customer loader, profile + optional 30d behavioral sliders, 4 KPI cards, SHAP bars, What-If intervention simulator, Retention insight card | Primary interactive decision view |
| **Predict churn** | Full interactive controls + persona presets + customer loader | Mirrors live scoring controls |
| **Batch CSV** | Sample 10-customer cohort loader or custom CSV upload, `POST /predict/batch` execution, ranked Revenue-at-Risk table, CSV download | Supports multi-account triage |
| **Analytics** | Contract, Tenure Band, Internet Service & Payment Method churn breakdowns, Revenue at Risk KPI, Global RF Importances, and interactive Cost-Benefit ROI threshold slider | Hydrated from `GET /analytics` |
| **Explainability** | Lists top 5 SHAP drivers (`display_name`, signed impact) color-coded by risk direction | Works once live prediction runs |
| **History** | Persists session `/predict` assessments in `localStorage` with timestamp, customer summary, % and risk tier + Clear action | Survives page reloads |

---

## 4. Failure, Cold-Start & Recovery Flows

- **Serverless Cold Start (`~6s`):** On first request after inactivity, `isPredicting` prevents duplicate submissions until the backend responds.
- **Network / CORS / HTTP `>= 400` Failure:** Caught in `runPrediction()` `try/catch`; sets `predictionError`, renders an inline alert banner (`role="alert"`) with **Retry** / **Dismiss** buttons, shows error toast, and re-enables the predict button in `finally`.
- **Empty State Handling:** Before running a live prediction, `.shap-box`, `Explainability`, and `History` display clear empty-state guidance.
