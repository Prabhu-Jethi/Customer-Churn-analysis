from typing import Literal, Optional

from pydantic import BaseModel, Field


class CustomerData(BaseModel):
    """Input payload matching the Telco customer profile schema plus optional telemetry."""

    customerID: Optional[str] = None
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=120)
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["No", "No phone service", "Yes"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    PaperlessBilling: Literal["Yes", "No"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    InternetService: Literal["Fiber optic", "DSL", "No"]
    usage_change_30d: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    avg_login_count_30: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    support_tickets_count_30: Optional[int] = Field(default=None, ge=0, le=50)


class SimulationInterventions(BaseModel):
    """Counterfactual retention interventions for What-If simulation."""

    Contract: Optional[Literal["Month-to-month", "One year", "Two year"]] = None
    TechSupport: Optional[Literal["No", "No internet service", "Yes"]] = None
    OnlineSecurity: Optional[Literal["No", "No internet service", "Yes"]] = None
    PaymentMethod: Optional[
        Literal[
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
    ] = None
    discount_pct: float = Field(default=0.0, ge=0.0, le=50.0)


class SimulationRequest(BaseModel):
    """Request body for counterfactual churn reduction simulation."""

    customer: CustomerData
    interventions: SimulationInterventions


class BatchPredictionRequest(BaseModel):
    """Request body for vectorized batch customer scoring."""

    customers: list[CustomerData] = Field(min_length=1, max_length=200)
