import asyncio
import json
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from services.prediction_services import DISPLAY_NAMES  # noqa: E402


async def _asgi_request(method: str, path: str, body: dict | None = None, origin: str | None = None):
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"host", b"testserver")]
    if body is not None:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(raw_body)).encode("ascii")))
    if origin:
        headers.append((b"origin", origin.encode("ascii")))

    route_path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": route_path,
        "raw_path": route_path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 443),
    }

    sent = []
    body_sent = False

    async def receive():
        nonlocal body_sent
        if body_sent:
            return {"type": "http.disconnect"}
        body_sent = True
        return {"type": "http.request", "body": raw_body, "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)

    status = 500
    resp_headers = {}
    chunks = []
    for msg in sent:
        if msg["type"] == "http.response.start":
            status = msg["status"]
            resp_headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in msg.get("headers", [])}
        elif msg["type"] == "http.response.body":
            chunks.append(msg.get("body", b""))

    payload = b"".join(chunks).decode("utf-8")
    return status, resp_headers, json.loads(payload) if payload else None


def call_asgi(method: str, path: str, body: dict | None = None, origin: str | None = None):
    return asyncio.run(_asgi_request(method, path, body=body, origin=origin))


def base_customer(**overrides):
    data = {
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
    data.update(overrides)
    return data


class TestChurnAPI(unittest.TestCase):
    def test_health_and_root_endpoints(self):
        st_root, _, body_root = call_asgi("GET", "/")
        self.assertEqual(st_root, 200)
        self.assertEqual(body_root["status"], "healthy")

        st_health, hdrs, body_health = call_asgi("GET", "/health", origin="https://churniq-next.vercel.app")
        self.assertEqual(st_health, 200)
        self.assertEqual(body_health, {"status": "ok"})
        self.assertEqual(hdrs.get("access-control-allow-origin"), "https://churniq-next.vercel.app")

    def test_expanded_analytics_endpoint(self):
        st, _, data = call_asgi("GET", "/analytics")
        self.assertEqual(st, 200)
        self.assertEqual(data["total_customers"], 7043)
        self.assertAlmostEqual(data["overall_churn_rate"], 26.5, delta=0.2)
        self.assertGreater(data["monthly_revenue_at_risk"], 100000)
        self.assertEqual(len(data["tenure_cohorts"]), 4)
        self.assertEqual(len(data["internet_services"]), 3)
        self.assertEqual(len(data["payment_methods"]), 4)
        self.assertEqual(len(data["top_model_drivers"]), 6)
        rates = {item["contract"]: item["churn_rate"] for item in data["contracts"]}
        self.assertGreater(rates["Month-to-month"], rates["One year"])
        self.assertGreater(rates["One year"], rates["Two year"])

    def test_customers_listing_and_lookup(self):
        st, _, listing = call_asgi("GET", "/customers?limit=6")
        self.assertEqual(st, 200)
        self.assertEqual(listing["count"], 6)
        first_id = listing["customers"][0]["customerID"]

        st_detail, _, detail = call_asgi("GET", f"/customers/{first_id}")
        self.assertEqual(st_detail, 200)
        self.assertEqual(detail["customerID"], first_id)

        st_missing, _, _ = call_asgi("GET", "/customers/DOES-NOT-EXIST")
        self.assertEqual(st_missing, 404)

    def test_predict_risk_tiers_and_behavioral_overrides(self):
        _, _, high = call_asgi(
            "POST",
            "/predict",
            base_customer(tenure=2, MonthlyCharges=99.0, TotalCharges=198.0, Contract="Month-to-month"),
        )
        _, _, med = call_asgi(
            "POST",
            "/predict",
            base_customer(tenure=40, MonthlyCharges=65.0, TotalCharges=2600.0, Contract="Month-to-month"),
        )
        _, _, low = call_asgi(
            "POST",
            "/predict",
            base_customer(
                tenure=60,
                MonthlyCharges=45.0,
                TotalCharges=2700.0,
                Contract="Two year",
                InternetService="DSL",
                TechSupport="Yes",
                OnlineSecurity="Yes",
            ),
        )

        self.assertEqual(high["risk_level"], "high")
        self.assertEqual(high["prediction"], 1)
        self.assertEqual(med["risk_level"], "medium")
        self.assertEqual(low["risk_level"], "low")
        self.assertEqual(low["prediction"], 0)
        self.assertGreater(high["churn_probability"], med["churn_probability"])
        self.assertGreater(med["churn_probability"], low["churn_probability"])

        # Explicit behavioral override drops engagement into high risk even at longer tenure
        _, _, behavioral_high = call_asgi(
            "POST",
            "/predict",
            base_customer(
                tenure=40,
                MonthlyCharges=65.0,
                Contract="Month-to-month",
                usage_change_30d=-0.28,
                avg_login_count_30=4.0,
                support_tickets_count_30=5,
            ),
        )
        self.assertGreater(behavioral_high["churn_probability"], med["churn_probability"])

    def test_drivers_and_closed_loop_recommendations(self):
        st, _, data = call_asgi(
            "POST",
            "/predict",
            base_customer(tenure=35, MonthlyCharges=70.0, TotalCharges=2450.0, Contract="Month-to-month"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(len(data["drivers"]), 5)
        for driver in data["drivers"]:
            self.assertNotIn(driver["display_name"], DISPLAY_NAMES.keys())
            self.assertIn(driver["direction"], {"increases_risk", "reduces_risk"})
        categories = {a["category"] for a in data["recommendations"]["actions"]}
        self.assertIn("SHAP Primary Driver", categories)

    def test_what_if_retention_simulation(self):
        req = {
            "customer": base_customer(tenure=4, MonthlyCharges=95.0, TotalCharges=380.0, Contract="Month-to-month"),
            "interventions": {
                "Contract": "Two year",
                "TechSupport": "Yes",
                "OnlineSecurity": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "discount_pct": 10.0,
            },
        }
        st, _, data = call_asgi("POST", "/simulate", req)
        self.assertEqual(st, 200)
        self.assertLess(data["simulated"]["churn_probability"], data["baseline"]["churn_probability"])
        self.assertLess(data["risk_delta_pct"], 0.0)
        self.assertGreater(data["expected_annual_revenue_saved"], 0.0)
        self.assertAlmostEqual(data["simulated"]["monthly_charges"], 85.5, places=2)

    def test_batch_prediction_endpoint(self):
        customers = [
            base_customer(customerID="B1", tenure=2, MonthlyCharges=99.0, TotalCharges=198.0),
            base_customer(customerID="B2", tenure=40, MonthlyCharges=65.0, TotalCharges=2600.0),
            base_customer(
                customerID="B3",
                tenure=60,
                MonthlyCharges=45.0,
                TotalCharges=2700.0,
                Contract="Two year",
                InternetService="DSL",
                TechSupport="Yes",
                OnlineSecurity="Yes",
            ),
        ]
        st, _, data = call_asgi("POST", "/predict/batch", {"customers": customers})
        self.assertEqual(st, 200)
        self.assertEqual(data["total"], 3)
        self.assertEqual(sum(data["risk_counts"].values()), 3)
        self.assertGreater(data["total_annual_revenue_at_risk"], 0.0)
        probs = [r["churn_probability"] for r in data["results"]]
        self.assertEqual(probs, sorted(probs, reverse=True))

        st_empty, _, _ = call_asgi("POST", "/predict/batch", {"customers": []})
        self.assertEqual(st_empty, 422)

    def test_invalid_inputs_return_422(self):
        st_contract, _, _ = call_asgi("POST", "/predict", base_customer(Contract="Invalid"))
        self.assertEqual(st_contract, 422)

        st_tenure, _, _ = call_asgi("POST", "/predict", base_customer(tenure=-5))
        self.assertEqual(st_tenure, 422)


if __name__ == "__main__":
    unittest.main()
