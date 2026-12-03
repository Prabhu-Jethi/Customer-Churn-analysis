import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from schemas.prediction import CustomerData
from services.prediction_services import predict_churn
from services.recommendation_service import generate_recommendations

DEFAULT_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "https://churniq-next.vercel.app",
]

DATA_FILE = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

app = FastAPI(
    title="Churn-Analysis API",
    description="Customer churn prediction and retention intelligence API",
    version="1.0.0",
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


@lru_cache(maxsize=1)
def _compute_dataset_analytics() -> dict:
    if not DATA_FILE.exists():
        return {
            "total_customers": 7043,
            "overall_churn_rate": 26.5,
            "contracts": [
                {"contract": "Month-to-month", "churn_rate": 42.7},
                {"contract": "One year", "churn_rate": 11.3},
                {"contract": "Two year", "churn_rate": 2.8},
            ],
        }

    df = pd.read_csv(DATA_FILE, usecols=["Contract", "Churn"])
    df["churn_flag"] = (df["Churn"] == "Yes").astype(int)
    grouped = (df.groupby("Contract")["churn_flag"].mean() * 100.0).round(1).to_dict()
    ordered_contracts = ["Month-to-month", "One year", "Two year"]
    return {
        "total_customers": int(len(df)),
        "overall_churn_rate": round(float(df["churn_flag"].mean() * 100.0), 1),
        "contracts": [
            {"contract": name, "churn_rate": float(grouped.get(name, 0.0))}
            for name in ordered_contracts
        ],
    }


@app.get("/")
def root():
    return {
        "message": "App is running",
        "status": "healthy",
    }


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {
        "status": "ok",
    }


@app.get("/analytics")
def dataset_analytics():
    return _compute_dataset_analytics()


@app.post("/predict")
def predict(customer: CustomerData):
    customer_dict = customer.model_dump()
    prediction, probability, drivers = predict_churn(customer_dict)

    if probability < 0.25:
        risk_level = "low"
    elif probability < 0.50:
        risk_level = "medium"
    else:
        risk_level = "high"

    recommendations = generate_recommendations(
        customer_dict,
        probability,
        drivers,
    )

    return {
        "prediction": prediction,
        "churn_probability": round(probability, 4),
        "churn_percentage": round(probability * 100, 2),
        "risk_level": risk_level,
        "model": "Random Forest",
        "drivers": drivers,
        "recommendations": recommendations,
    }
