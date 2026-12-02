import sys
from pathlib import Path

import joblib
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from services.feature_service import get_customer_features  # noqa: E402
from src.preprocessing import preprocess_input  # noqa: E402

MODEL_PATH = BASE_DIR / "models" / "model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_columns = joblib.load(FEATURES_PATH)
explainer = shap.TreeExplainer(model)

DISPLAY_NAMES = {
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "tenure": "Customer tenure",
    "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines",
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Technical support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
    "PaperlessBilling": "Paperless billing",
    "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges",
    "avg_login_count_30": "Avg daily logins (30d)",
    "active_days_30": "Active days (30d)",
    "avg_feature_usage_30": "Avg feature usage (30d)",
    "avg_session_minutes_30": "Avg session minutes (30d)",
    "support_tickets_count_30": "Support tickets (30d)",
    "avg_resolution_hours_30": "Avg ticket resolution hrs (30d)",
    "avg_login_count_90": "Avg daily logins (90d)",
    "active_days_90": "Active days (90d)",
    "avg_feature_usage_90": "Avg feature usage (90d)",
    "usage_change_30d": "Usage trend (30d vs 90d)",
    "login_change_30d": "Login trend (30d vs 90d)",
    "days_since_last_activity": "Days since last activity",
}

# Behavioral cohort anchors derived from master_training_data.csv medians
_LOW_BEHAVIOR = {
    "avg_login_count_30": 12.3,
    "active_days_30": 30,
    "avg_feature_usage_30": 29.7,
    "avg_session_minutes_30": 103.8,
    "support_tickets_count_30": 0,
    "avg_resolution_hours_30": 0.4,
    "avg_login_count_90": 12.5,
    "active_days_90": 90,
    "avg_feature_usage_90": 30.2,
    "usage_change_30d": -0.015,
    "login_change_30d": -0.015,
    "days_since_last_activity": 0,
}

_MID_BEHAVIOR = {
    "avg_login_count_30": 10.5,
    "active_days_30": 30,
    "avg_feature_usage_30": 27.6,
    "avg_session_minutes_30": 96.0,
    "support_tickets_count_30": 1,
    "avg_resolution_hours_30": 0.8,
    "avg_login_count_90": 10.8,
    "active_days_90": 90,
    "avg_feature_usage_90": 28.2,
    "usage_change_30d": -0.020,
    "login_change_30d": -0.021,
    "days_since_last_activity": 0,
}

_HIGH_BEHAVIOR = {
    "avg_login_count_30": 5.7,
    "active_days_30": 30,
    "avg_feature_usage_30": 16.7,
    "avg_session_minutes_30": 58.9,
    "support_tickets_count_30": 3,
    "avg_resolution_hours_30": 3.5,
    "avg_login_count_90": 7.3,
    "active_days_90": 90,
    "avg_feature_usage_90": 21.2,
    "usage_change_30d": -0.206,
    "login_change_30d": -0.215,
    "days_since_last_activity": 0,
}

_INTEGER_BEHAVIOR_KEYS = {
    "active_days_30",
    "active_days_90",
    "support_tickets_count_30",
    "days_since_last_activity",
}


def _interpolate_behavior(profile_a: dict, profile_b: dict, t: float) -> dict:
    result = {}
    for key, start in profile_a.items():
        val = start + (profile_b[key] - start) * t
        result[key] = round(val) if key in _INTEGER_BEHAVIOR_KEYS else round(val, 4)
    return result


def estimate_behavioral_features(customer_data: dict) -> dict:
    """Estimate realistic in-distribution behavioral telemetry when customerID is absent."""
    tenure = max(0, int(customer_data.get("tenure", 0)))
    charges = float(customer_data.get("MonthlyCharges", 65.0))
    contract = customer_data.get("Contract", "Month-to-month")

    risk_signal = {"Month-to-month": 0.42, "One year": 0.20, "Two year": 0.04}.get(contract, 0.25)
    risk_signal += (1.0 - min(tenure, 60) / 60.0) * 0.34
    risk_signal += max(0.0, min(1.0, (charges - 35.0) / 85.0)) * 0.14

    if customer_data.get("InternetService") == "Fiber optic":
        risk_signal += 0.05
    if customer_data.get("TechSupport") == "No":
        risk_signal += 0.03
    if customer_data.get("OnlineSecurity") == "No":
        risk_signal += 0.02

    risk_signal = max(0.0, min(1.0, risk_signal))
    if risk_signal < 0.65:
        return _interpolate_behavior(_LOW_BEHAVIOR, _MID_BEHAVIOR, risk_signal / 0.65)
    return _interpolate_behavior(_MID_BEHAVIOR, _HIGH_BEHAVIOR, (risk_signal - 0.65) / 0.35)


def format_shap_feature(feature: str, impact: float) -> dict:
    """Convert internal model feature names into human-readable format."""
    if feature.startswith("Contract_"):
        contract = feature.replace("Contract_", "")
        display_name = f"{contract} contract"
        feature_group = "Contract"
    elif feature.startswith("PaymentMethod_"):
        payment = feature.replace("PaymentMethod_", "")
        display_name = f"{payment} payment"
        feature_group = "Payment Method"
    elif feature.startswith("InternetService_"):
        service = feature.replace("InternetService_", "")
        display_name = f"{service} internet service"
        feature_group = "Internet Service"
    else:
        display_name = DISPLAY_NAMES.get(feature, feature)
        feature_group = display_name

    direction = "increases_risk" if impact > 0 else "reduces_risk"
    absolute_impact = abs(impact)
    if absolute_impact >= 0.50:
        importance = "High"
    elif absolute_impact >= 0.20:
        importance = "Medium"
    else:
        importance = "Low"

    return {
        "feature": feature_group,
        "display_name": display_name,
        "impact": round(float(impact), 4),
        "direction": direction,
        "importance": importance,
    }


def predict_churn(customer_data: dict):
    """Run churn probability scoring and top-5 SHAP driver extraction."""
    payload = dict(customer_data)
    customer_id = payload.get("customerID")
    behavioral_features = get_customer_features(customer_id) if customer_id else None

    if not behavioral_features:
        behavioral_features = estimate_behavioral_features(payload)

    behavioral_features.pop("customerID", None)
    payload.update(behavioral_features)
    customer_data.update(behavioral_features)

    features = preprocess_input(payload)
    probability = float(model.predict_proba(features.values)[0][1])
    prediction = int(probability >= 0.50)

    shap_values = explainer.shap_values(features)
    if isinstance(shap_values, list):
        values = shap_values[1][0]
    elif len(getattr(shap_values, "shape", [])) == 3:
        values = shap_values[0, :, 1]
    else:
        values = shap_values[0]

    explanations = [
        format_shap_feature(feature, float(shap_value))
        for feature, shap_value in zip(feature_columns, values)
    ]
    explanations.sort(key=lambda item: abs(item["impact"]), reverse=True)

    return prediction, probability, explanations[:5]
