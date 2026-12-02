import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.prediction_services import (  # noqa: E402
    DISPLAY_NAMES,
    estimate_behavioral_features,
    feature_columns,
    format_shap_feature,
)
from src.preprocessing import preprocess_input  # noqa: E402


def make_customer_payload(**overrides):
    payload = {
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
        "MonthlyCharges": 75.0,
        "TotalCharges": 900.0,
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
    }
    payload.update(overrides)
    return payload


class TestPreprocessingAndFeatures(unittest.TestCase):
    def test_estimated_behavior_matches_trained_columns(self):
        payload = make_customer_payload()
        behavior = estimate_behavioral_features(payload)
        missing = set(behavior.keys()) - set(feature_columns)
        self.assertEqual(missing, set())
        self.assertEqual(len(behavior), 12)
        self.assertIn("login_change_30d", behavior)
        self.assertIn("days_since_last_activity", behavior)
        self.assertGreaterEqual(behavior["usage_change_30d"], -0.5)
        self.assertLessEqual(behavior["usage_change_30d"], 0.5)

    def test_preprocess_input_returns_38_aligned_columns(self):
        payload = make_customer_payload()
        payload.update(estimate_behavioral_features(payload))
        df = preprocess_input(payload)
        self.assertEqual(df.shape, (1, 38))
        self.assertEqual(list(df.columns), list(feature_columns))

    def test_preprocess_rejects_invalid_categorical(self):
        payload = make_customer_payload(Partner="Invalid")
        with self.assertRaises(ValueError):
            preprocess_input(payload)

    def test_all_trained_features_have_readable_shap_labels(self):
        for feature in feature_columns:
            formatted = format_shap_feature(feature, 0.12)
            self.assertNotIn("_", formatted["display_name"], msg=f"Unmapped feature: {feature}")
        self.assertIn("login_change_30d", DISPLAY_NAMES)


if __name__ == "__main__":
    unittest.main()
