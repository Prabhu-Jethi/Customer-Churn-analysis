"use client";

import React, { useEffect, useMemo, useState } from "react";

const workflowData = [
  ["01 · Customer data", "Start with the customer story.", "Profile, tenure, contract and service attributes become the input to the prediction layer."],
  ["02 · ML prediction", "Turn customer attributes into risk.", "The selected Random Forest model produces a probability score that can be consumed by the product layer."],
  ["03 · SHAP analysis", "Explain why the score changed.", "Feature-level contributions surface the strongest risk drivers instead of leaving the prediction as a black box."],
  ["04 · Retention action", "Convert risk into a next step.", "Prioritize the customer and recommend an intervention based on the strongest signals."],
];

const DEFAULT_ANALYTICS = {
  total_customers: 7043,
  overall_churn_rate: 26.5,
  contracts: [
    { contract: "Month-to-month", churn_rate: 42.7 },
    { contract: "One year", churn_rate: 11.3 },
    { contract: "Two year", churn_rate: 2.8 },
  ],
};

const PERSONA_PRESETS = [
  {
    label: "High-risk newcomer",
    tenure: 2,
    charges: 99,
    contract: "monthly",
    internetService: "Fiber optic",
    techSupport: "No",
    onlineSecurity: "No",
    paymentMethod: "Electronic check",
  },
  {
    label: "Mid-risk switcher",
    tenure: 40,
    charges: 65,
    contract: "monthly",
    internetService: "Fiber optic",
    techSupport: "No",
    onlineSecurity: "No",
    paymentMethod: "Electronic check",
  },
  {
    label: "Loyal two-year",
    tenure: 60,
    charges: 45,
    contract: "two",
    internetService: "DSL",
    techSupport: "Yes",
    onlineSecurity: "Yes",
    paymentMethod: "Bank transfer (automatic)",
  },
];

const defaults = {
  tenure: 40,
  charges: 65,
  contract: "monthly",
  internetService: "Fiber optic",
  techSupport: "No",
  onlineSecurity: "No",
  paymentMethod: "Electronic check",
};

const TABS = [
  ["overview", "Overview"],
  ["predict", "Predict churn"],
  ["analytics", "Analytics"],
  ["explain", "Explainability"],
  ["history", "History"],
];

function scoreCustomer(tenure, charges, contract, internetService, techSupport, onlineSecurity) {
  let risk = 0.08;
  risk += Math.max(0, (48 - tenure) / 48) * 0.24;
  risk += Math.max(0, (charges - 40) / 80) * 0.14;
  risk += contract === "monthly" ? 0.26 : contract === "one" ? 0.10 : -0.05;
  if (internetService === "Fiber optic") risk += 0.06;
  if (techSupport === "No") risk += 0.05;
  if (onlineSecurity === "No") risk += 0.04;
  return Math.max(0.03, Math.min(0.97, risk));
}

function getRiskClass(risk) {
  return risk < 0.25 ? "low" : risk < 0.50 ? "medium" : "high";
}

function getRiskLabel(risk) {
  return risk < 0.25 ? "Low risk" : risk < 0.50 ? "Medium risk" : "High risk";
}

function getRecommendation(risk) {
  if (risk >= 0.50) {
    return [
      "Prioritize this customer.",
      "Offer a contract incentive and technical support option to reduce churn risk.",
    ];
  }
  if (risk >= 0.25) {
    return [
      "Monitor this customer.",
      "Consider proactive outreach and a service review before risk increases.",
    ];
  }
  return [
    "Maintain the relationship.",
    "Customer signals are relatively stable. Continue engagement and monitor changes.",
  ];
}

function formatContractLabel(contract) {
  return contract === "monthly" ? "Month-to-month" : contract === "one" ? "One year" : "Two year";
}

export default function Home() {
  const [workflowStep, setWorkflowStep] = useState(0);
  const [appTab, setAppTab] = useState("overview");
  const [tenure, setTenure] = useState(defaults.tenure);
  const [charges, setCharges] = useState(defaults.charges);
  const [contract, setContract] = useState(defaults.contract);
  const [internetService, setInternetService] = useState(defaults.internetService);
  const [techSupport, setTechSupport] = useState(defaults.techSupport);
  const [onlineSecurity, setOnlineSecurity] = useState(defaults.onlineSecurity);
  const [paymentMethod, setPaymentMethod] = useState(defaults.paymentMethod);

  const [toast, setToast] = useState("");
  const [modalOpen, setModalOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiPrediction, setApiPrediction] = useState(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState(null);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [analyticsData, setAnalyticsData] = useState(DEFAULT_ANALYTICS);

  useEffect(() => {
    const API_URL = process.env.NEXT_PUBLIC_API_URL;
    if (!API_URL) return;

    let active = true;
    fetch(`${API_URL}/analytics`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data?.contracts?.length) {
          setAnalyticsData(data);
        }
      })
      .catch(() => {
        // Retain verified static Telco dataset defaults if backend is warming or offline.
      });
    return () => {
      active = false;
    };
  }, []);

  const prediction = useMemo(() => {
    const risk = scoreCustomer(tenure, charges, contract, internetService, techSupport, onlineSecurity);
    const rc = getRiskClass(risk);
    return {
      risk,
      rc,
      pct: (risk * 100).toFixed(1),
      label: getRiskLabel(risk),
      recommendation: getRecommendation(risk),
    };
  }, [tenure, charges, contract, internetService, techSupport, onlineSecurity]);

  const displayedPrediction = apiPrediction
    ? {
        pct: Number(apiPrediction.churn_percentage).toFixed(1),
        label: `${apiPrediction.risk_level} risk`,
        rc: apiPrediction.risk_level.toLowerCase(),
        risk: Number(apiPrediction.churn_probability),
      }
    : prediction;

  const displayedRecommendation = apiPrediction?.recommendations?.actions?.length
    ? {
        title: apiPrediction.recommendations.actions[0].action,
        text: apiPrediction.recommendations.actions
          .slice(0, 3)
          .map((item) => item.reason)
          .join(" "),
      }
    : {
        title: prediction.recommendation[0],
        text: prediction.recommendation[1],
      };

  function notify(message) {
    setToast(message);
    window.clearTimeout(window.__churnToast);
    window.__churnToast = window.setTimeout(() => setToast(""), 2400);
  }

  function scrollTo(id) {
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
    setMenuOpen(false);
  }

  function clearStalePrediction() {
    setApiPrediction(null);
    setPredictionError(null);
  }

  function buildCustomerPayload() {
    const hasInternet = internetService !== "No";
    return {
      gender: "Male",
      SeniorCitizen: 0,
      Partner: "Yes",
      Dependents: "No",
      tenure: Number(tenure),
      PhoneService: "Yes",
      MultipleLines: "No",
      OnlineSecurity: hasInternet ? onlineSecurity : "No internet service",
      OnlineBackup: hasInternet ? "No" : "No internet service",
      DeviceProtection: hasInternet ? "No" : "No internet service",
      TechSupport: hasInternet ? techSupport : "No internet service",
      StreamingTV: hasInternet ? "No" : "No internet service",
      StreamingMovies: hasInternet ? "No" : "No internet service",
      PaperlessBilling: "Yes",
      MonthlyCharges: Number(charges),
      TotalCharges: Number(tenure) * Number(charges),
      Contract: formatContractLabel(contract),
      PaymentMethod: paymentMethod,
      InternetService: internetService,
    };
  }

  async function runPrediction() {
    const API_URL = process.env.NEXT_PUBLIC_API_URL;
    if (!API_URL) {
      const msg = "NEXT_PUBLIC_API_URL is not configured.";
      setPredictionError(msg);
      notify(msg);
      return;
    }

    setIsPredicting(true);
    setPredictionError(null);

    try {
      const customerData = buildCustomerPayload();
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(customerData),
      });

      const rawResponse = await response.text();
      if (!response.ok) {
        throw new Error(`Backend returned ${response.status}: ${rawResponse}`);
      }

      const result = JSON.parse(rawResponse);
      setApiPrediction(result);

      setPredictionHistory((prev) => [
        {
          id: `CUST_${10294 + prev.length}`,
          summary: `${tenure} mo · ${formatContractLabel(contract)} · $${charges}`,
          pct: Number(result.churn_percentage).toFixed(1),
          riskLevel: result.risk_level,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
        ...prev.slice(0, 7),
      ]);

      notify("Live Random Forest prediction updated.");
    } catch (error) {
      console.error("Prediction error:", error);
      setPredictionError(error.message);
      notify(`Prediction failed: ${error.message}`);
    } finally {
      setIsPredicting(false);
    }
  }

  function applyPreset(preset) {
    setTenure(preset.tenure);
    setCharges(preset.charges);
    setContract(preset.contract);
    setInternetService(preset.internetService);
    setTechSupport(preset.techSupport);
    setOnlineSecurity(preset.onlineSecurity);
    setPaymentMethod(preset.paymentMethod);
    clearStalePrediction();
    notify(`Preset applied: ${preset.label}`);
  }

  function resetPrediction() {
    setTenure(defaults.tenure);
    setCharges(defaults.charges);
    setContract(defaults.contract);
    setInternetService(defaults.internetService);
    setTechSupport(defaults.techSupport);
    setOnlineSecurity(defaults.onlineSecurity);
    setPaymentMethod(defaults.paymentMethod);
    clearStalePrediction();
    setAppTab("overview");
    notify("Customer prediction reset.");
  }

  function handleInternetChange(value) {
    setInternetService(value);
    if (value === "No") {
      setTechSupport("No internet service");
      setOnlineSecurity("No internet service");
    } else {
      if (techSupport === "No internet service") setTechSupport("No");
      if (onlineSecurity === "No internet service") setOnlineSecurity("No");
    }
    clearStalePrediction();
  }

  function openAnalytics() {
    setAppTab("analytics");
    scrollTo("preview");
  }

  const contractName = contract === "monthly" ? "Monthly" : contract === "one" ? "1 year" : "2 year";
  const hasInternet = internetService !== "No";

  function renderControls() {
    return (
      <>
        <div className="preset-row">
          <span className="preset-label">Quick test personas:</span>
          <div className="preset-actions">
            {PERSONA_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                className="preset-btn"
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <div className="interactive-controls">
          <div className="control">
            <label>
              Tenure <output>{tenure}</output> mo
            </label>
            <input
              type="range"
              min="1"
              max="72"
              value={tenure}
              onChange={(e) => {
                setTenure(Number(e.target.value));
                clearStalePrediction();
              }}
            />
          </div>
          <div className="control">
            <label>
              Monthly charges <output>${charges}</output>
            </label>
            <input
              type="range"
              min="20"
              max="120"
              value={charges}
              onChange={(e) => {
                setCharges(Number(e.target.value));
                clearStalePrediction();
              }}
            />
          </div>
          <div className="control">
            <label>Contract</label>
            <select
              value={contract}
              onChange={(e) => {
                setContract(e.target.value);
                clearStalePrediction();
              }}
            >
              <option value="monthly">Month-to-month</option>
              <option value="one">One year</option>
              <option value="two">Two year</option>
            </select>
          </div>
          <button
            className="predict-btn"
            onClick={runPrediction}
            disabled={isPredicting}
          >
            {isPredicting ? "Predicting..." : "Run prediction →"}
          </button>

          <div className="controls-secondary">
            <div className="control">
              <label>Internet service</label>
              <select
                value={internetService}
                onChange={(e) => handleInternetChange(e.target.value)}
              >
                <option value="Fiber optic">Fiber optic</option>
                <option value="DSL">DSL</option>
                <option value="No">No internet</option>
              </select>
            </div>
            <div className="control">
              <label>Tech support</label>
              <select
                value={hasInternet ? techSupport : "No internet service"}
                disabled={!hasInternet}
                onChange={(e) => {
                  setTechSupport(e.target.value);
                  clearStalePrediction();
                }}
              >
                {hasInternet ? (
                  <>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </>
                ) : (
                  <option value="No internet service">No internet service</option>
                )}
              </select>
            </div>
            <div className="control">
              <label>Online security</label>
              <select
                value={hasInternet ? onlineSecurity : "No internet service"}
                disabled={!hasInternet}
                onChange={(e) => {
                  setOnlineSecurity(e.target.value);
                  clearStalePrediction();
                }}
              >
                {hasInternet ? (
                  <>
                    <option value="No">No</option>
                    <option value="Yes">Yes</option>
                  </>
                ) : (
                  <option value="No internet service">No internet service</option>
                )}
              </select>
            </div>
            <div className="control">
              <label>Payment method</label>
              <select
                value={paymentMethod}
                onChange={(e) => {
                  setPaymentMethod(e.target.value);
                  clearStalePrediction();
                }}
              >
                <option value="Electronic check">Electronic check</option>
                <option value="Mailed check">Mailed check</option>
                <option value="Bank transfer (automatic)">Bank transfer (auto)</option>
                <option value="Credit card (automatic)">Credit card (auto)</option>
              </select>
            </div>
          </div>
        </div>
      </>
    );
  }

  return (
    <>
      <div className="page-glow" />

      <header className={`nav ${menuOpen ? "nav-open" : ""}`}>
        <a className="brand" href="#product" onClick={() => setMenuOpen(false)}>
          <span className="brand-mark">C</span>
          <span>
            <strong>ChurnIQ</strong>
            <small>Retention intelligence</small>
          </span>
        </a>

        <nav className="nav-links">
          <a className="active" href="#product">
            Product
          </a>
          <a href="#intelligence">Intelligence</a>
          <a href="#workflow">How it works</a>
          <a href="#analytics">Analytics</a>
        </nav>

        <button className="nav-cta" onClick={() => scrollTo("preview")}>
          Launch platform <span>↗</span>
        </button>
        <button
          className="menu-btn"
          aria-label="Open menu"
          onClick={() => setMenuOpen((v) => !v)}
        >
          ☰
        </button>
      </header>

      <main>
        <section className="hero" id="product">
          <div className="hero-copy">
            <div className="eyebrow">
              <span /> AI-powered customer retention
            </div>
            <h1>
              Know who will churn.
              <br />
              <em>Know why.</em>
            </h1>
            <p className="hero-sub">
              Predict customer churn with machine learning, understand the
              drivers behind every prediction, and turn risk signals into
              smarter retention decisions.
            </p>
            <div className="hero-actions">
              <button
                className="primary-btn"
                onClick={() => scrollTo("preview")}
              >
                Explore the platform <span>→</span>
              </button>
              <button
                className="secondary-btn"
                onClick={() => scrollTo("workflow")}
              >
                See how it works <span>↗</span>
              </button>
            </div>
            <div className="hero-proof">
              <div>
                <strong>0.92</strong>
                <span>ROC-AUC</span>
              </div>
              <div>
                <strong>87.4%</strong>
                <span>Churn recall (@ 0.25)</span>
              </div>
              <div>
                <strong>{analyticsData.total_customers.toLocaleString()}</strong>
                <span>Customers analyzed</span>
              </div>
            </div>
          </div>

          <div className="hero-visual">
            <div className="orbital-grid" />
            <div className="hero-orb">
              <div className="orb-core">C</div>
              <div className="orbit orbit-1" />
              <div className="orbit orbit-2" />
              <div className="signal-card card-one">
                <span>{apiPrediction ? "Live risk score" : "Preview score"}</span>
                <b>{displayedPrediction.pct}%</b>
                <small className={`status-${displayedPrediction.rc}`}>
                  {displayedPrediction.label}
                </small>
              </div>
              <div className="signal-card card-two">
                <span>Model</span>
                <b>Random Forest</b>
                <small>ROC-AUC 0.92</small>
              </div>
              <div className="signal-card card-three">
                <span>Top driver</span>
                <b>
                  {apiPrediction?.drivers?.[0]?.feature || "Contract"}
                </b>
                <small>
                  {apiPrediction?.drivers?.[0]?.display_name || formatContractLabel(contract)}
                </small>
              </div>
            </div>
          </div>
        </section>

        <section className="logo-strip">
          <span>BUILT FOR DATA-DRIVEN RETENTION</span>
          <div className="tech-list">
            <b>Python</b>
            <b>Random Forest</b>
            <b>SHAP</b>
            <b>FastAPI</b>
            <b>Next.js</b>
          </div>
        </section>

        <section className="intro section" id="intelligence">
          <div className="section-kicker">
            ONE PLATFORM · THREE INTELLIGENCE LAYERS
          </div>
          <h2>
            From customer data to
            <br />
            <em>retention action.</em>
          </h2>
          <p className="section-lead">
            ChurnIQ turns a model prediction into a clear, explainable customer
            story.
          </p>
          <div className="feature-grid">
            <article className="feature-card feature-large green-card">
              <span className="pill">01 · Predict</span>
              <h3>
                See risk before
                <br />
                customers leave.
              </h3>
              <p>
                Generate a probability-based churn score from customer profile
                and service information.
              </p>
              <div className="mini-chart">
                {[34, 48, 41, 67, 54, 82, 74, 93].map((h, i) => (
                  <i key={i} style={{ height: `${h}%` }} />
                ))}
              </div>
            </article>
            <article className="feature-card image-card">
              <div className="mock-person" />
              <div className="image-overlay">
                <span className="pill">02 · Explain</span>
                <h3>
                  Every prediction
                  <br />
                  has a reason.
                </h3>
                <p>
                  SHAP-based explanations surface the strongest drivers behind
                  individual predictions.
                </p>
              </div>
            </article>
            <article className="feature-card compact-card">
              <span className="icon-bubble">↗</span>
              <span className="pill">03 · Act</span>
              <h3>
                Turn risk into
                <br />
                retention strategy.
              </h3>
              <p>
                Translate customer risk signals into practical next-step
                recommendations.
              </p>
            </article>
            <article className="feature-card metric-card">
              <div className="metric-top">
                <span>Model performance</span>
                <span className="dot" />
              </div>
              <strong>92.3%</strong>
              <p>ROC-AUC achieved by the selected Random Forest model.</p>
              <div className="metric-line">
                <span />
              </div>
            </article>
          </div>
        </section>

        <section className="workflow section" id="workflow">
          <div className="workflow-copy">
            <div className="section-kicker">HOW THE INTELLIGENCE WORKS</div>
            <h2>
              A complete ML story,
              <br />
              <em>not just a score.</em>
            </h2>
            <p>
              The experience connects prediction, explainability and business
              action into one simple flow.
            </p>
          </div>
          <div className="pipeline">
            {workflowData.map((item, i) => (
              <div className="pipeline-wrap" key={item[0]}>
                <button
                  className={`pipeline-step ${
                    workflowStep === i ? "active" : ""
                  }`}
                  onClick={() => setWorkflowStep(i)}
                >
                  <span>{item[0].slice(0, 2)}</span>
                  <b>{item[0].slice(5)}</b>
                  <small>
                    {
                      [
                        "Profile + services",
                        "Random Forest inference",
                        "Why the score changed",
                        "Prioritized response",
                      ][i]
                    }
                  </small>
                </button>
                {i < 3 && <div className="pipeline-arrow">→</div>}
              </div>
            ))}
            <div className="pipeline-detail">
              <span>{workflowData[workflowStep][0]}</span>
              <strong>{workflowData[workflowStep][1]}</strong>
              <p>{workflowData[workflowStep][2]}</p>
            </div>
          </div>
        </section>

        <section className="product-preview section" id="preview">
          <div className="preview-heading">
            <div>
              <div className="section-kicker">PRODUCT EXPERIENCE</div>
              <h2>
                Risk intelligence at
                <br />
                <em>a glance.</em>
              </h2>
            </div>
            <p>
              Designed to make complex ML outputs understandable for business
              users.
            </p>
          </div>

          <div className="app-window">
            <div className="app-top">
              <div className="app-brand">
                <span className="brand-mark small">C</span> ChurnIQ
              </div>
              <div className="app-status">
                <span /> {apiPrediction ? "Live API scored" : "Preview · Ready for FastAPI"}
              </div>
            </div>
            <div className="app-body">
              <aside className="app-side">
                {TABS.map(([id, label]) => (
                  <button
                    key={id}
                    className={appTab === id ? "side-active" : ""}
                    onClick={() => setAppTab(id)}
                  >
                    {label}
                  </button>
                ))}
              </aside>

              <div className="app-main">
                <div className="app-title">
                  <div>
                    <small>Customer risk profile</small>
                    <h3>CUST_10294</h3>
                  </div>
                  <button onClick={resetPrediction}>Reset</button>
                </div>

                <div className="mobile-tabs">
                  {TABS.map(([id, label]) => (
                    <button
                      key={id}
                      className={appTab === id ? "side-active" : ""}
                      onClick={() => setAppTab(id)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <div className="app-metrics">
                  <div className={`risk-card risk-${displayedPrediction.rc}`}>
                    <small>{apiPrediction ? "Churn probability" : "Estimated probability"}</small>
                    <strong
                      className={`risk-number risk-${displayedPrediction.rc}`}
                    >
                      {displayedPrediction.pct}%
                    </strong>
                    <span className={`risk-badge ${displayedPrediction.rc}`}>
                      {displayedPrediction.label}
                    </span>
                  </div>
                  <div>
                    <small>Tenure</small>
                    <strong>{tenure} mo</strong>
                    <span>
                      {tenure < 18 ? "Short tenure" : "Established customer"}
                    </span>
                  </div>
                  <div>
                    <small>Monthly charges</small>
                    <strong>${charges}</strong>
                    <span>
                      {charges > 60 ? "Above median" : "Moderate charges"}
                    </span>
                  </div>
                  <div>
                    <small>Contract</small>
                    <strong>{contractName}</strong>
                    <span>{internetService}</span>
                  </div>
                </div>

                {predictionError && (
                  <div className="error-banner" role="alert">
                    <span>Unable to reach prediction API: {predictionError}</span>
                    <div className="error-actions">
                      <button type="button" onClick={runPrediction} disabled={isPredicting}>
                        Retry
                      </button>
                      <button type="button" onClick={() => setPredictionError(null)}>
                        Dismiss
                      </button>
                    </div>
                  </div>
                )}

                {appTab === "overview" && (
                  <>
                    {renderControls()}
                    <div className="app-lower">
                      <div className="shap-box">
                        <div className="box-head">
                          <b>Why this customer is at risk</b>
                          <span>
                            {apiPrediction ? "SHAP · Random Forest" : "Run prediction for SHAP"}
                          </span>
                        </div>
                        {apiPrediction?.drivers?.length ? (
                          apiPrediction.drivers.map((driver, index) => {
                            const reduces = driver.direction === "reduces_risk";
                            return (
                              <div className="bar-row" key={`${driver.feature}-${index}`}>
                                <span>{driver.display_name}</span>
                                <i>
                                  <em
                                    className={reduces ? "bar-safe" : "bar-risk"}
                                    style={{
                                      width: `${Math.min(
                                        100,
                                        Math.max(12, Math.abs(driver.impact) * 280)
                                      )}%`,
                                    }}
                                  />
                                </i>
                                <b className={reduces ? "risk-reducing" : "risk-increasing"}>
                                  {reduces ? "" : "+"}
                                  {Number(driver.impact).toFixed(2)}
                                </b>
                              </div>
                            );
                          })
                        ) : (
                          <p className="shap-empty">
                            Click <strong>Run prediction</strong> to compute live SHAP feature attributions from FastAPI.
                          </p>
                        )}
                      </div>
                      <div className="recommendation">
                        <span className="pill">Retention insight</span>
                        <h4>{displayedRecommendation.title}</h4>
                        <p>{displayedRecommendation.text}</p>
                        <button onClick={() => setModalOpen(true)}>
                          View recommendation →
                        </button>
                      </div>
                    </div>
                  </>
                )}

                {appTab === "predict" && (
                  <>
                    {renderControls()}
                    <div className="view-card" style={{ marginTop: "12px" }}>
                      <span className="pill">Prediction workspace</span>
                      <h4>Live model scoring ready.</h4>
                      <p>
                        Adjust tenure, monthly charges, contract, internet service, support, or payment method above,
                        then click <strong>Run prediction</strong> to score with the FastAPI Random Forest endpoint.
                      </p>
                    </div>
                  </>
                )}

                {appTab === "analytics" && (
                  <div className="view-card">
                    <span className="pill">Analytics · Telco Dataset</span>
                    <h4>Contract churn rate</h4>
                    <div className="mini-bars">
                      {analyticsData.contracts.map((row) => (
                        <div key={row.contract}>
                          <span>{row.contract}</span>
                          <i>
                            <em
                              style={{
                                width: `${Math.min(100, Math.max(8, (row.churn_rate / 48) * 100))}%`,
                              }}
                            />
                          </i>
                          <b>{row.churn_rate.toFixed(1)}%</b>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {appTab === "explain" && (
                  <div className="view-card">
                    <span className="pill">SHAP explanation</span>
                    <h4>Why this customer is at risk.</h4>
                    {apiPrediction?.drivers?.length ? (
                      <>
                        <p>
                          Top 5 TreeExplainer feature contributions computed for this customer profile:
                        </p>
                        <div className="explain-grid">
                          {apiPrediction.drivers.map((driver, index) => {
                            const reduces = driver.direction === "reduces_risk";
                            return (
                              <React.Fragment key={`${driver.feature}-${index}`}>
                                <span>{driver.display_name}</span>
                                <b className={reduces ? "risk-reducing" : "risk-increasing"}>
                                  {reduces ? "" : "+"}
                                  {Number(driver.impact).toFixed(2)}
                                </b>
                              </React.Fragment>
                            );
                          })}
                        </div>
                      </>
                    ) : (
                      <p>
                        Run a live prediction from <strong>Overview</strong> or <strong>Predict churn</strong> to view
                        SHAP-based feature attributions for this customer.
                      </p>
                    )}
                  </div>
                )}

                {appTab === "history" && (
                  <div className="view-card">
                    <span className="pill">Session history</span>
                    <h4>Recent live assessments</h4>
                    {predictionHistory.length > 0 ? (
                      predictionHistory.map((item, idx) => (
                        <div className="history-row" key={`${item.id}-${idx}`}>
                          <span>
                            {item.time} · {item.id} ({item.summary})
                          </span>
                          <b className={`status-${item.riskLevel}`}>
                            {item.pct}% · {item.riskLevel}
                          </b>
                        </div>
                      ))
                    ) : (
                      <p>
                        No live predictions recorded in this session yet. Click <strong>Run prediction</strong> to log
                        and compare customer assessments.
                      </p>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="analytics section" id="analytics">
          <div className="analytics-copy">
            <div className="section-kicker">ANALYTICS</div>
            <h2>
              See the patterns
              <br />
              behind <em>churn.</em>
            </h2>
            <p>
              Understand where risk concentrates across contracts, tenure,
              services and customer segments.
            </p>
            <button className="secondary-btn" onClick={openAnalytics}>
              Explore analytics ↗
            </button>
          </div>
          <div className="analytics-panel">
            <div className="panel-head">
              <span>Churn rate by contract</span>
              <small>Dataset · {analyticsData.total_customers.toLocaleString()} customers</small>
            </div>
            {analyticsData.contracts.map((row) => (
              <div className="contract-row" key={row.contract}>
                <span>{row.contract}</span>
                <i>
                  <em
                    style={{
                      width: `${Math.min(100, Math.max(8, (row.churn_rate / 48) * 100))}%`,
                    }}
                  />
                </i>
                <b>{row.churn_rate.toFixed(1)}%</b>
              </div>
            ))}
            <div className="donut">
              <span>
                <strong>{analyticsData.overall_churn_rate.toFixed(1)}%</strong>
                <small>overall churn</small>
              </span>
            </div>
          </div>
        </section>

        <section className="cta section">
          <div className="cta-glow" />
          <div className="section-kicker">CUSTOMER RETENTION, REIMAGINED</div>
          <h2>
            Turn churn prediction into
            <br />
            <em>retention intelligence.</em>
          </h2>
          <p>Explore risk. Understand the why. Take action.</p>
          <button className="primary-btn" onClick={() => scrollTo("preview")}>
            Explore ChurnIQ →
          </button>
        </section>
      </main>

      {toast && (
        <div className="toast show" role="status">
          {toast}
        </div>
      )}

      {modalOpen && (
        <div
          className="modal-backdrop open"
          onClick={(e) => {
            if (e.target === e.currentTarget) setModalOpen(false);
          }}
        >
          <div className="modal">
            <button
              className="modal-close"
              aria-label="Close"
              onClick={() => setModalOpen(false)}
            >
              ×
            </button>
            <span className="pill">Retention recommendation</span>
            <h3>{displayedRecommendation.title}</h3>
            <p>
              {displayedRecommendation.text} Current estimated churn
              probability: {displayedPrediction.pct}%
            </p>
            <div className="modal-actions">
              <button
                className="primary-btn"
                onClick={() => {
                  setModalOpen(false);
                  notify("Recommendation acknowledged.");
                }}
              >
                Continue
              </button>
            </div>
          </div>
        </div>
      )}

      <footer>
        <div className="brand">
          <span className="brand-mark">C</span>
          <span>
            <strong>ChurnIQ</strong>
            <small>Customer retention intelligence</small>
          </span>
        </div>
        <div className="footer-right">
          <div className="footer-links">
            <a href="https://github.com/Prabhu-Jethi" target="_blank" rel="noreferrer" className="footer-icon" aria-label="GitHub">
              <svg viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round">
                <path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"></path>
              </svg>
            </a>
            <a href="https://linkedin.com/in/prabhu-jethi" target="_blank" rel="noreferrer" className="footer-icon" aria-label="LinkedIn">
              <svg viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round">
                <path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-2-2 2 2 0 0 0-2 2v7h-4v-7a6 6 0 0 1 6-6z"></path>
                <rect x="2" y="9" width="4" height="12"></rect>
                <circle cx="4" cy="4" r="2"></circle>
              </svg>
            </a>
            <a href="mailto:prabhujethi9@gmail.com" className="footer-icon" aria-label="Email">
              <svg viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" strokeWidth="2" fill="none" strokeLinecap="round" strokeLinejoin="round">
                <path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"></path>
                <polyline points="22,6 12,13 2,6"></polyline>
              </svg>
            </a>
          </div>
          <span>
            © 2026 ChurnIQ · Made with ❤️ by Prabhu
          </span>
        </div>
      </footer>
    </>
  );
}
