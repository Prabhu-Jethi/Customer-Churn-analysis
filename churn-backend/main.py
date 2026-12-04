import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from schemas.prediction import BatchPredictionRequest, CustomerData, SimulationRequest
from services.feature_service import get_customer_profile, list_sample_customers
from services.prediction_services import (
    get_global_feature_importances,
    predict_batch_churn,
    predict_churn,
)
from services.recommendation_service import generate_recommendations

DEFAULT_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://churniq-next.vercel.app",
]

DATA_FILE = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

app = FastAPI(
    title="Churn-Analysis API",
    description="Customer churn prediction, explainability, and retention simulation API",
    version="2.0.0",
)


def _get_allowed_origins() -> list[str]:
    env_origins = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not env_origins:
        return DEFAULT_ORIGINS
    return [origin.strip() for origin in env_origins.split(",") if origin.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _risk_level(probability: float) -> str:
    if probability < 0.25:
        return "low"
    if probability < 0.50:
        return "medium"
    return "high"


def _group_rates(df: pd.DataFrame, col: str, order: list[str], label_key: str) -> list[dict]:
    grouped = (df.groupby(col, observed=False)["churn_flag"].mean() * 100.0).round(1).to_dict()
    return [{label_key: name, "churn_rate": float(grouped.get(name, 0.0))} for name in order]


@lru_cache(maxsize=1)
def _compute_dataset_analytics() -> dict:
    top_drivers = get_global_feature_importances(top_n=6)
    if not DATA_FILE.exists():
        return {
            "total_customers": 7043,
            "overall_churn_rate": 26.5,
            "monthly_revenue_at_risk": 139130.85,
            "annual_revenue_at_risk": 1669570.20,
            "contracts": [
                {"contract": "Month-to-month", "churn_rate": 42.7},
                {"contract": "One year", "churn_rate": 11.3},
                {"contract": "Two year", "churn_rate": 2.8},
            ],
            "tenure_cohorts": [
                {"cohort": "0-12m", "churn_rate": 47.4},
                {"cohort": "13-24m", "churn_rate": 28.7},
                {"cohort": "25-48m", "churn_rate": 20.4},
                {"cohort": "49+m", "churn_rate": 9.5},
            ],
            "internet_services": [
                {"service": "Fiber optic", "churn_rate": 41.9},
                {"service": "DSL", "churn_rate": 19.0},
                {"service": "No", "churn_rate": 7.4},
            ],
            "payment_methods": [
                {"method": "Electronic check", "churn_rate": 45.3},
                {"method": "Mailed check", "churn_rate": 19.1},
                {"method": "Bank transfer (automatic)", "churn_rate": 16.7},
                {"method": "Credit card (automatic)", "churn_rate": 15.2},
            ],
            "top_model_drivers": top_drivers,
        }

    cols = ["Contract", "tenure", "InternetService", "PaymentMethod", "MonthlyCharges", "Churn"]
    df = pd.read_csv(DATA_FILE, usecols=cols)
    df["churn_flag"] = (df["Churn"] == "Yes").astype(int)
    df["tenure_band"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 120],
        labels=["0-12m", "13-24m", "25-48m", "49+m"],
    )
    monthly_risk = float(df.loc[df["churn_flag"] == 1, "MonthlyCharges"].sum())
    return {
        "total_customers": int(len(df)),
        "overall_churn_rate": round(float(df["churn_flag"].mean() * 100.0), 1),
        "monthly_revenue_at_risk": round(monthly_risk, 2),
        "annual_revenue_at_risk": round(monthly_risk * 12.0, 2),
        "contracts": _group_rates(df, "Contract", ["Month-to-month", "One year", "Two year"], "contract"),
        "tenure_cohorts": _group_rates(df, "tenure_band", ["0-12m", "13-24m", "25-48m", "49+m"], "cohort"),
        "internet_services": _group_rates(df, "InternetService", ["Fiber optic", "DSL", "No"], "service"),
        "payment_methods": _group_rates(
            df,
            "PaymentMethod",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            "method",
        ),
        "top_model_drivers": top_drivers,
    }


@app.get("/")
def root():
    return {"message": "App is running", "status": "healthy"}


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok"}


@app.get("/analytics")
def dataset_analytics():
    return _compute_dataset_analytics()


@app.get("/customers")
def list_customers(limit: int = Query(default=15, ge=1, le=50)):
    customers = list_sample_customers(limit=limit)
    return {"count": len(customers), "customers": customers}


@app.get("/customers/{customer_id}")
def get_customer(customer_id: str):
    profile = get_customer_profile(customer_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found")
    return profile


@app.post("/predict")
def predict(customer: CustomerData):
    customer_dict = customer.model_dump()
    prediction, probability, drivers = predict_churn(customer_dict)
    risk_level = _risk_level(probability)
    recommendations = generate_recommendations(customer_dict, probability, drivers)

    return {
        "prediction": prediction,
        "churn_probability": round(probability, 4),
        "churn_percentage": round(probability * 100, 2),
        "risk_level": risk_level,
        "model": "Random Forest",
        "drivers": drivers,
        "recommendations": recommendations,
    }


def _apply_interventions(baseline: dict, interventions: dict) -> dict:
    simulated = dict(baseline)
    for field in ("Contract", "TechSupport", "OnlineSecurity", "PaymentMethod"):
        if interventions.get(field) is not None:
            simulated[field] = interventions[field]

    if simulated.get("InternetService") == "No":
        simulated["TechSupport"] = "No internet service"
        simulated["OnlineSecurity"] = "No internet service"

    discount = float(interventions.get("discount_pct", 0.0))
    if discount > 0.0:
        discounted_monthly = round(float(simulated["MonthlyCharges"]) * (1.0 - discount / 100.0), 2)
        simulated["MonthlyCharges"] = discounted_monthly
        if int(simulated["tenure"]) <= 1:
            simulated["TotalCharges"] = discounted_monthly

    return simulated


@app.post("/simulate")
def simulate_retention(request: SimulationRequest):
    baseline_dict = request.customer.model_dump()
    _, base_prob, _ = predict_churn(dict(baseline_dict))

    simulated_dict = _apply_interventions(baseline_dict, request.interventions.model_dump())
    sim_pred, sim_prob, sim_drivers = predict_churn(simulated_dict)

    sim_monthly = float(simulated_dict["MonthlyCharges"])
    expected_annual_saved = max(0.0, base_prob - sim_prob) * sim_monthly * 12.0

    return {
        "baseline": {
            "churn_probability": round(base_prob, 4),
            "churn_percentage": round(base_prob * 100.0, 2),
            "risk_level": _risk_level(base_prob),
            "monthly_charges": round(float(baseline_dict["MonthlyCharges"]), 2),
        },
        "simulated": {
            "prediction": sim_pred,
            "churn_probability": round(sim_prob, 4),
            "churn_percentage": round(sim_prob * 100.0, 2),
            "risk_level": _risk_level(sim_prob),
            "monthly_charges": round(sim_monthly, 2),
        },
        "risk_delta_pct": round((sim_prob - base_prob) * 100.0, 2),
        "expected_annual_revenue_saved": round(expected_annual_saved, 2),
        "drivers": sim_drivers,
        "recommendations": generate_recommendations(simulated_dict, sim_prob, sim_drivers),
    }


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    raw_customers = [item.model_dump() for item in request.customers]
    scored = predict_batch_churn(raw_customers)

    results = []
    counts = {"high": 0, "medium": 0, "low": 0}
    total_annual_risk = 0.0

    for idx, (item, pred, prob) in enumerate(scored):
        level = _risk_level(prob)
        counts[level] += 1
        annual_rev_risk = prob * float(item["MonthlyCharges"]) * 12.0
        total_annual_risk += annual_rev_risk
        recs = generate_recommendations(item, prob, [])
        results.append({
            "customerID": item.get("customerID") or f"ROW_{idx + 1}",
            "tenure": int(item["tenure"]),
            "Contract": item["Contract"],
            "MonthlyCharges": round(float(item["MonthlyCharges"]), 2),
            "prediction": pred,
            "churn_probability": round(prob, 4),
            "churn_percentage": round(prob * 100.0, 2),
            "risk_level": level,
            "annual_revenue_at_risk": round(annual_rev_risk, 2),
            "top_action": recs["actions"][0]["action"] if recs["actions"] else "",
        })

    results.sort(key=lambda row: row["churn_probability"], reverse=True)
    return {
        "total": len(results),
        "risk_counts": counts,
        "total_annual_revenue_at_risk": round(total_annual_risk, 2),
        "results": results,
    }
