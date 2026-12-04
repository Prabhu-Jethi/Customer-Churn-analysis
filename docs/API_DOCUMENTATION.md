# API Documentation — ChurnIQ FastAPI Service

- **Production Base URL:** `https://churniq-server-fast.vercel.app`
- **Local Development URL:** `http://localhost:8000`
- **Interactive OpenAPI / Swagger UI:** `http://localhost:8000/docs` (or `https://churniq-server-fast.vercel.app/docs`)
- **API Version:** `1.0.0` (`churn-backend/main.py`)

---

## 1. CORS & Authentication Policy

- **Authentication:** None currently required (public portfolio demonstration endpoint). Adding API key / bearer authentication and rate limiting is tracked in [`docs/TASKS.md`](./TASKS.md).
- **CORS Allowed Origins (`CORSMiddleware`):** Configured via optional comma-separated `ALLOWED_ORIGINS` environment variable, defaulting to:
  - `http://localhost:3000`
  - `http://127.0.0.1:3000`
  - `https://churniq-next.vercel.app`
- **Allowed Methods & Headers:** `*` (`allow_credentials=True`).

---

## 2. Endpoints Overview

| Method | Path | Purpose | Typical Latency (Warm) |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | Root service banner & health summary | `~0.4s – 0.7s` |
| `GET`, `HEAD` | `/health` | Uptime & readiness probe | `~0.4s – 0.6s` |
| `GET` | `/analytics` | Aggregate Telco contract, tenure, internet, payment churn rates, revenue at risk & global RF importances | `< 0.1s` (cached) |
| `GET` | `/customers` | Curated/sampled list of real Telco customer profiles + 30d behavioral telemetry (`?limit=15`) | `< 0.1s` (cached) |
| `GET` | `/customers/{customer_id}` | Retrieve full profile + behavioral snapshot for a single Telco customer ID | `< 0.1s` (cached) |
| `POST` | `/predict` | Compute churn probability, risk level, top 5 SHAP drivers & closed-loop retention actions | `~0.45s – 0.90s` |
| `POST` | `/simulate` | Counterfactual What-If offer simulation returning baseline vs simulated probability, delta & annual revenue saved | `~0.50s – 1.0s` |
| `POST` | `/predict/batch` | Vectorized scoring for up to `200` customer records with cohort risk counts & revenue-at-risk summary | `< 0.50s` |

---

## 3. Endpoint Specifications

### 3.1 `GET /`
Returns a minimal status payload confirming the FastAPI application has booted.

**Response (`200 OK`):**
```json
{
  "message": "App is running",
  "status": "healthy"
}
```

---

### 3.2 `GET /health` (and `HEAD /health`)
Lightweight uptime check endpoint used by monitors and deployment probes.

**Response (`200 OK`):**
```json
{
  "status": "ok"
}
```

---

### 3.3 `POST /predict`
Runs preprocessing, Random Forest probability scoring, SHAP `TreeExplainer` attribution, and retention recommendation generation for a single customer profile.

#### Request Schema (`CustomerData` — `schemas/prediction.py`)
All 19 fields are required in the JSON request body:

| Field | Type | Expected Values / Range |
| :--- | :--- | :--- |
| `gender` | `string` | `"Female"` \| `"Male"` |
| `SeniorCitizen` | `integer` | `0` \| `1` |
| `Partner` | `string` | `"Yes"` \| `"No"` |
| `Dependents` | `string` | `"Yes"` \| `"No"` |
| `tenure` | `integer` | Months with company (`0` – `72`+) |
| `PhoneService` | `string` | `"Yes"` \| `"No"` |
| `MultipleLines` | `string` | `"No"` \| `"No phone service"` \| `"Yes"` |
| `OnlineSecurity` | `string` | `"No"` \| `"No internet service"` \| `"Yes"` |
| `OnlineBackup` | `string` | `"No"` \| `"No internet service"` \| `"Yes"` |
| `DeviceProtection` | `string` | `"No"` \| `"No internet service"` \| `"Yes"` |
| `TechSupport` | `string` | `"No"` \| `"No internet service"` \| `"Yes"` |
| `StreamingTV` | `string` | `"No"` \| `"No internet service"` \| `"Yes"` |
| `StreamingMovies` | `string` | `"No"` \| `"No internet service"` \| `"Yes"` |
| `PaperlessBilling` | `string` | `"Yes"` \| `"No"` |
| `MonthlyCharges` | `float` | Monthly bill amount in USD (e.g., `20.0` – `120.0`) |
| `TotalCharges` | `float` | Cumulative billed charges in USD (e.g., `tenure * MonthlyCharges`) |
| `Contract` | `string` | `"Month-to-month"` \| `"One year"` \| `"Two year"` |
| `PaymentMethod` | `string` | `"Electronic check"` \| `"Mailed check"` \| `"Bank transfer (automatic)"` \| `"Credit card (automatic)"` |
| `InternetService` | `string` | `"Fiber optic"` \| `"DSL"` \| `"No"` |

#### Example Request (`curl`)
```bash
curl -X POST https://churniq-server-fast.vercel.app/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "PaperlessBilling": "Yes",
    "MonthlyCharges": 75,
    "TotalCharges": 900,
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check",
    "InternetService": "Fiber optic"
  }'
```

#### Response Schema (`200 OK`)

| Field | Type | Description |
| :--- | :--- | :--- |
| `prediction` | `integer` | Binary class (`0` or `1`) from `model.predict()` |
| `churn_probability` | `float` | Predicted class-1 probability rounded to 4 decimals (`0.0000 – 1.0000`) |
| `churn_percentage` | `float` | Probability expressed as `0.00 – 100.00` |
| `risk_level` | `string` | `"low"` (`< 0.25`), `"medium"` (`0.25 <= p < 0.50`), `"high"` (`>= 0.50`) |
| `model` | `string` | `"Random Forest"` |
| `drivers` | `array<object>` | Top 5 SHAP feature impacts sorted descending by `abs(impact)` |
| `drivers[].feature` | `string` | Feature group label |
| `drivers[].display_name` | `string` | Human-readable label |
| `drivers[].impact` | `float` | Signed SHAP contribution (`> 0` increases churn risk, `< 0` reduces risk) |
| `drivers[].direction` | `string` | `"increases_risk"` \| `"reduces_risk"` |
| `drivers[].importance` | `string` | `"High"` (`>= 0.50`), `"Medium"` (`>= 0.20`), `"Low"` (`< 0.20`) |
| `recommendations` | `object` | `{ "priority": "Low" \| "Medium" \| "High" \| "Critical", "actions": [...] }` |
| `recommendations.actions[]` | `object` | `{ "category": string, "action": string, "reason": string }` |

#### Risk & Priority Threshold Mapping

| Probability Range | `risk_level` | `recommendations.priority` |
| :--- | :---: | :---: |
| `< 0.25` | `low` | `Low` |
| `0.25 <= p < 0.50` | `medium` | `Medium` |
| `0.50 <= p < 0.60` | `high` | `High` |
| `>= 0.60` | `high` | `Critical` |

#### Optional Behavioral Override Fields (`CustomerData`)
All 19 Telco fields remain required; callers may optionally pass `customerID` or real-time 30-day behavioral overrides:

| Field | Type | Range / Default | Description |
| :--- | :--- | :---: | :--- |
| `customerID` | `string \| null` | `null` | Loads stored behavioral snapshot from `master_training_data.csv` when matched |
| `usage_change_30d` | `float \| null` | `-1.0 .. 1.0` | Relative 30d vs 90d usage change ratio (e.g. `-0.20` = `-20%`) |
| `avg_login_count_30` | `float \| null` | `0.0 .. 100.0` | Average daily logins over the trailing 30 days |
| `support_tickets_count_30` | `integer \| null` | `0 .. 50` | Support tickets opened over the trailing 30 days |

---

### 3.4 `GET /customers` & `GET /customers/{customer_id}`
- `GET /customers?limit=15`: Returns balanced sample accounts across contract types from `master_training_data.csv` (each formatted for direct hydration into `POST /predict`).
- `GET /customers/{customer_id}`: Returns the full record for a single `customerID` (`404 Not Found` if unknown).

---

### 3.5 `POST /simulate`
Evaluates a baseline `CustomerData` profile alongside an `interventions` object (`Contract`, `TechSupport`, `OnlineSecurity`, `PaymentMethod`, `discount_pct` `0–50`):
- Returns `baseline` & `simulated` risk percentages, `risk_delta_pct`, `monthly_charge_after_discount`, `expected_annual_revenue_saved`, and updated `simulated_drivers`.

---

### 3.6 `POST /predict/batch`
Accepts `{ "customers": CustomerData[] }` (`1 .. 200` items) and returns cohort summary totals (`total`, `high_risk`, `medium_risk`, `low_risk`, `total_annual_revenue_at_risk`) plus sorted per-customer risk scores and primary recommended action.

---

#### Error Responses

| Status Code | Cause | Current Behavior |
| :---: | :--- | :--- |
| `422 Unprocessable Entity` | Missing required fields, unrecognized enum (`Literal[...]`), or out-of-range numeric values (`Field(ge=0)`) | FastAPI automatic Pydantic validation JSON |
| `500 Internal Server Error` | Unexpected internal error or missing model artifact | Server error JSON response |
