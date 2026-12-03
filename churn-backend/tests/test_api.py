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

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "https",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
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

    def test_analytics_endpoint_matches_telco_rates(self):
        st, _, data = call_asgi("GET", "/analytics")
        self.assertEqual(st, 200)
        self.assertEqual(data["total_customers"], 7043)
        self.assertAlmostEqual(data["overall_churn_rate"], 26.5, delta=0.2)
        rates = {item["contract"]: item["churn_rate"] for item in data["contracts"]}
        self.assertGreater(rates["Month-to-month"], rates["One year"])
        self.assertGreater(rates["One year"], rates["Two year"])

    def test_predict_risk_tiers_and_calibration(self):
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
        self.assertGreaterEqual(high["churn_probability"], 0.50)

        self.assertEqual(med["risk_level"], "medium")
        self.assertGreaterEqual(med["churn_probability"], 0.25)
        self.assertLess(med["churn_probability"], 0.50)

        self.assertEqual(low["risk_level"], "low")
        self.assertEqual(low["prediction"], 0)
        self.assertLess(low["churn_probability"], 0.25)

        self.assertGreater(high["churn_probability"], med["churn_probability"])
        self.assertGreater(med["churn_probability"], low["churn_probability"])

    def test_drivers_human_readable_and_recommendations_present(self):
        st, _, data = call_asgi(
            "POST",
            "/predict",
            base_customer(tenure=2, MonthlyCharges=99.0, TotalCharges=198.0, Contract="Month-to-month"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(len(data["drivers"]), 5)
        for driver in data["drivers"]:
            self.assertNotIn(driver["display_name"], DISPLAY_NAMES.keys())
            self.assertIn(driver["direction"], {"increases_risk", "reduces_risk"})
        self.assertGreaterEqual(len(data["recommendations"]["actions"]), 1)

    def test_invalid_inputs_return_422(self):
        st_contract, _, _ = call_asgi("POST", "/predict", base_customer(Contract="Invalid"))
        self.assertEqual(st_contract, 422)

        st_tenure, _, _ = call_asgi("POST", "/predict", base_customer(tenure=-5))
        self.assertEqual(st_tenure, 422)


if __name__ == "__main__":
    unittest.main()
