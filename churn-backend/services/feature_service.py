from functools import lru_cache
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

PROFILE_FILE = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BEHAVIOR_FILE = DATA_DIR / "behavioral_features.csv"
MASTER_FILE = DATA_DIR / "master_training_data.csv"

PROFILE_API_FIELDS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "usage_change_30d",
    "avg_login_count_30",
    "support_tickets_count_30",
]


def build_master_features():
    profiles = pd.read_csv(PROFILE_FILE)
    behavior = pd.read_csv(BEHAVIOR_FILE)
    behavior = behavior.rename(columns={"customer_id": "customerID"})

    master_df = profiles.merge(behavior, on="customerID", how="left")
    behavior_cols = behavior.columns.drop("customerID")
    master_df[behavior_cols] = master_df[behavior_cols].fillna(0)

    master_df.to_csv(MASTER_FILE, index=False)
    print(f"Master dataset created successfully with shape: {master_df.shape}")
    return master_df


@lru_cache(maxsize=1)
def _load_master_df() -> pd.DataFrame:
    df = pd.read_csv(MASTER_FILE)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", float("nan")), errors="coerce").fillna(0.0)
    return df


def _format_customer_record(row: dict) -> dict:
    record = {}
    for field in PROFILE_API_FIELDS:
        val = row.get(field)
        if field in {"SeniorCitizen", "tenure", "support_tickets_count_30"}:
            record[field] = int(val)
        elif field in {"MonthlyCharges", "TotalCharges", "usage_change_30d", "avg_login_count_30"}:
            record[field] = round(float(val), 4)
        else:
            record[field] = str(val)
    return record


def get_customer_features(customer_id: str):
    master_df = _load_master_df()
    customer_data = master_df[master_df["customerID"] == customer_id]
    if customer_data.empty:
        return None
    return customer_data.iloc[0].to_dict()


def get_customer_profile(customer_id: str):
    row = get_customer_features(customer_id)
    if not row:
        return None
    return _format_customer_record(row)


def list_sample_customers(limit: int = 15) -> list[dict]:
    """Return balanced representative Telco customer accounts across contract types."""
    master_df = _load_master_df()
    per_group = max(1, limit // 3)
    cohorts = [
        master_df[(master_df["Contract"] == "Month-to-month") & (master_df["Churn"] == "Yes")].head(per_group),
        master_df[(master_df["Contract"] == "One year")].head(per_group),
        master_df[(master_df["Contract"] == "Two year") & (master_df["Churn"] == "No")].head(
            max(1, limit - 2 * per_group)
        ),
    ]
    sample_df = pd.concat(cohorts, ignore_index=True).head(limit)
    return [_format_customer_record(row) for row in sample_df.to_dict(orient="records")]


if __name__ == "__main__":
    build_master_features()
