import json
import os
import sys
import time
import urllib.error
import urllib.request


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_text(opener: urllib.request.OpenerDirector, url: str) -> tuple[int, str]:
    with opener.open(url, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _http_json(
    opener: urllib.request.OpenerDirector,
    method: str,
    url: str,
    payload: dict | None = None,
    headers: dict | None = None,
) -> tuple[int, dict, dict]:
    req_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with opener.open(req, timeout=15) as resp:
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, resp_headers, body


def _wait_ready(opener: urllib.request.OpenerDirector, url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            status, _ = _http_text(opener, url)
            if status == 200:
                return
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_err = err
            time.sleep(0.5)
    raise RuntimeError(f"Service did not become ready at {url}: {last_err}")


def run_smoke(backend_url: str, frontend_url: str) -> None:
    opener = _opener()
    _wait_ready(opener, f"{backend_url}/health")
    _wait_ready(opener, f"{frontend_url}/")

    fe_status, fe_html = _http_text(opener, f"{frontend_url}/")
    assert fe_status == 200 and "ChurnIQ" in fe_html, "Frontend SSR check failed"

    h_status, h_hdrs, h_body = _http_json(
        opener,
        "GET",
        f"{backend_url}/health",
        headers={"Origin": "https://churniq-next.vercel.app"},
    )
    assert h_status == 200 and h_body == {"status": "ok"}
    assert h_hdrs.get("access-control-allow-origin") == "https://churniq-next.vercel.app"

    a_status, _, analytics = _http_json(opener, "GET", f"{backend_url}/analytics")
    assert a_status == 200 and analytics["total_customers"] == 7043
    assert len(analytics["top_model_drivers"]) == 6

    c_status, _, listing = _http_json(opener, "GET", f"{backend_url}/customers?limit=5")
    assert c_status == 200 and listing["count"] == 5
    first_customer = listing["customers"][0]

    d_status, _, detail = _http_json(
        opener, "GET", f"{backend_url}/customers/{first_customer['customerID']}"
    )
    assert d_status == 200 and detail["customerID"] == first_customer["customerID"]

    sample_profile = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "PaperlessBilling": "Yes",
        "MonthlyCharges": 95.0,
        "TotalCharges": 285.0,
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
    }
    p_status, _, pred = _http_json(opener, "POST", f"{backend_url}/predict", payload=sample_profile)
    assert p_status == 200 and len(pred["drivers"]) == 5
    assert len(pred["recommendations"]["actions"]) >= 1

    s_status, _, sim = _http_json(
        opener,
        "POST",
        f"{backend_url}/simulate",
        payload={
            "customer": sample_profile,
            "interventions": {
                "Contract": "Two year",
                "TechSupport": "Yes",
                "OnlineSecurity": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "discount_pct": 10.0,
            },
        },
    )
    assert s_status == 200 and sim["risk_delta_pct"] < 0
    assert sim["expected_annual_revenue_saved"] > 0

    b_status, _, batch = _http_json(
        opener,
        "POST",
        f"{backend_url}/predict/batch",
        payload={"customers": listing["customers"]},
    )
    assert b_status == 200 and batch["total"] == 5
    probs = [row["churn_probability"] for row in batch["results"]]
    assert probs == sorted(probs, reverse=True)

    print(
        f"[SMOKE PASS] health={h_status}, analytics={analytics['total_customers']}, "
        f"predict={pred['churn_percentage']}%, sim_delta={sim['risk_delta_pct']}, "
        f"batch={batch['total']} sorted"
    )


if __name__ == "__main__":
    backend = os.getenv("SMOKE_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
    frontend = os.getenv("SMOKE_FRONTEND_URL", "http://127.0.0.1:3000").rstrip("/")
    try:
        run_smoke(backend, frontend)
    except Exception as exc:
        print(f"[SMOKE FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
