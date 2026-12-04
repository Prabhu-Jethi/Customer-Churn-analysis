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
  monthly_revenue_at_risk: 139130.85,
  annual_revenue_at_risk: 1669570.2,
  contracts: [
    { contract: "Month-to-month", churn_rate: 42.7 },
    { contract: "One year", churn_rate: 11.3 },
    { contract: "Two year", churn_rate: 2.8 },
  ],
  tenure_cohorts: [
    { cohort: "0-12m", churn_rate: 47.4 },
    { cohort: "13-24m", churn_rate: 28.7 },
    { cohort: "25-48m", churn_rate: 20.4 },
    { cohort: "49+m", churn_rate: 9.5 },
  ],
  internet_services: [
    { service: "Fiber optic", churn_rate: 41.9 },
    { service: "DSL", churn_rate: 19.0 },
    { service: "No", churn_rate: 7.4 },
  ],
  payment_methods: [
    { method: "Electronic check", churn_rate: 45.3 },
    { method: "Mailed check", churn_rate: 19.1 },
    { method: "Bank transfer (automatic)", churn_rate: 16.7 },
    { method: "Credit card (automatic)", churn_rate: 15.2 },
  ],
  top_model_drivers: [
    { feature: "Usage trend (30d vs 90d)", importance_pct: 14.7 },
    { feature: "Login trend (30d vs 90d)", importance_pct: 14.6 },
    { feature: "Month-to-month contract", importance_pct: 8.0 },
    { feature: "Avg daily logins (30d)", importance_pct: 7.6 },
    { feature: "Electronic check payment", importance_pct: 4.9 },
    { feature: "Avg feature usage (30d)", importance_pct: 4.8 },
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
  usageChangePct: -5,
  avgLogins: 10,
  supportTickets: 1,
};

const TABS = [
  ["overview", "Overview"],
  ["predict", "Predict churn"],
  ["batch", "Batch CSV"],
  ["analytics", "Analytics"],
  ["explain", "Explainability"],
  ["history", "History"],
];

const HISTORY_STORAGE_KEY = "churniq_history_v2";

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

function parseContractKey(contractStr) {
  if (contractStr === "One year") return "one";
  if (contractStr === "Two year") return "two";
  return "monthly";
}

function parseCsvRows(text) {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length && rows.length < 200; i += 1) {
    const values = lines[i].split(",").map((v) => v.trim());
    if (values.length !== headers.length) continue;
    const raw = Object.fromEntries(headers.map((h, idx) => [h, values[idx]]));
    const tenure = Math.max(0, Number(raw.tenure) || 0);
    const monthly = Math.max(0, Number(raw.MonthlyCharges) || 65);
    const total = Number(raw.TotalCharges) || tenure * monthly;
    rows.push({
      customerID: raw.customerID || `CSV_${i}`,
      gender: raw.gender === "Female" ? "Female" : "Male",
      SeniorCitizen: Number(raw.SeniorCitizen) === 1 ? 1 : 0,
      Partner: raw.Partner === "Yes" ? "Yes" : "No",
      Dependents: raw.Dependents === "Yes" ? "Yes" : "No",
      tenure,
      PhoneService: raw.PhoneService === "No" ? "No" : "Yes",
      MultipleLines: ["No", "No phone service", "Yes"].includes(raw.MultipleLines) ? raw.MultipleLines : "No",
      OnlineSecurity: ["No", "No internet service", "Yes"].includes(raw.OnlineSecurity) ? raw.OnlineSecurity : "No",
      OnlineBackup: ["No", "No internet service", "Yes"].includes(raw.OnlineBackup) ? raw.OnlineBackup : "No",
      DeviceProtection: ["No", "No internet service", "Yes"].includes(raw.DeviceProtection) ? raw.DeviceProtection : "No",
      TechSupport: ["No", "No internet service", "Yes"].includes(raw.TechSupport) ? raw.TechSupport : "No",
      StreamingTV: ["No", "No internet service", "Yes"].includes(raw.StreamingTV) ? raw.StreamingTV : "No",
      StreamingMovies: ["No", "No internet service", "Yes"].includes(raw.StreamingMovies) ? raw.StreamingMovies : "No",
      PaperlessBilling: raw.PaperlessBilling === "No" ? "No" : "Yes",
      MonthlyCharges: monthly,
      TotalCharges: total,
      Contract: ["Month-to-month", "One year", "Two year"].includes(raw.Contract) ? raw.Contract : "Month-to-month",
      PaymentMethod: [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
      ].includes(raw.PaymentMethod)
        ? raw.PaymentMethod
        : "Electronic check",
      InternetService: ["Fiber optic", "DSL", "No"].includes(raw.InternetService) ? raw.InternetService : "Fiber optic",
    });
  }
  return rows;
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

  const [customBehavior, setCustomBehavior] = useState(false);
  const [usageChangePct, setUsageChangePct] = useState(defaults.usageChangePct);
  const [avgLogins, setAvgLogins] = useState(defaults.avgLogins);
  const [supportTickets, setSupportTickets] = useState(defaults.supportTickets);

  const [sampleCustomers, setSampleCustomers] = useState([]);
  const [selectedCustomerId, setSelectedCustomerId] = useState("CUSTOM");
  const [loadedDemographics, setLoadedDemographics] = useState(null);

  const [toast, setToast] = useState("");
  const [modalOpen, setModalOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiPrediction, setApiPrediction] = useState(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictionError, setPredictionError] = useState(null);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [analyticsData, setAnalyticsData] = useState(DEFAULT_ANALYTICS);

  // What-If Simulator state
  const [simContract, setSimContract] = useState("One year");
  const [simTechSupport, setSimTechSupport] = useState(true);
  const [simOnlineSecurity, setSimOnlineSecurity] = useState(false);
  const [simAutoPay, setSimAutoPay] = useState(true);
  const [simDiscountPct, setSimDiscountPct] = useState(10);
  const [simResult, setSimResult] = useState(null);
  const [isSimulating, setIsSimulating] = useState(false);

  // ROI Cost-Benefit Calculator state
  const [offerCost, setOfferCost] = useState(35);
  const [customerLtv, setCustomerLtv] = useState(900);

  // Batch scoring state
  const [batchResult, setBatchResult] = useState(null);
  const [isBatchRunning, setIsBatchRunning] = useState(false);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(HISTORY_STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed)) setPredictionHistory(parsed);
      }
    } catch {
      // Ignore storage read errors in restricted browsers.
    }

    const API_URL = process.env.NEXT_PUBLIC_API_URL;
    if (!API_URL) return;

    let active = true;
    fetch(`${API_URL}/analytics`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data?.contracts?.length) {
          setAnalyticsData({ ...DEFAULT_ANALYTICS, ...data });
        }
      })
      .catch(() => {});

    fetch(`${API_URL}/customers?limit=15`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && Array.isArray(data?.customers)) {
          setSampleCustomers(data.customers);
        }
      })
      .catch(() => {});

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    try {
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(predictionHistory));
    } catch {
      // Ignore storage write errors.
    }
  }, [predictionHistory]);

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

  const activeCustomerId = selectedCustomerId !== "CUSTOM" ? selectedCustomerId : "CUSTOM_PROFILE";

  function notify(message) {
    setToast(message);
    window.clearTimeout(window.__churnToast);
    window.__churnToast = window.setTimeout(() => setToast(""), 2600);
  }

  function scrollTo(id) {
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
    setMenuOpen(false);
  }

  function clearStalePrediction(resetCustomer = true) {
    setApiPrediction(null);
    setSimResult(null);
    setPredictionError(null);
    if (resetCustomer) {
      setSelectedCustomerId("CUSTOM");
      setLoadedDemographics(null);
    }
  }

  function buildCustomerPayload(overrides = {}) {
    const nextTenure = overrides.tenure ?? Number(tenure);
    const nextCharges = overrides.charges ?? Number(charges);
    const nextContract = overrides.contract ?? contract;
    const nextInternet = overrides.internetService ?? internetService;
    const nextTech = overrides.techSupport ?? techSupport;
    const nextSec = overrides.onlineSecurity ?? onlineSecurity;
    const nextPay = overrides.paymentMethod ?? paymentMethod;
    const nextCustId = overrides.customerID !== undefined ? overrides.customerID : selectedCustomerId;
    const nextDemographics = overrides.demographics !== undefined ? overrides.demographics : loadedDemographics;

    const hasInternet = nextInternet !== "No";
    const base = {
      gender: nextDemographics?.gender || "Male",
      SeniorCitizen: nextDemographics?.SeniorCitizen ?? 0,
      Partner: nextDemographics?.Partner || "Yes",
      Dependents: nextDemographics?.Dependents || "No",
      tenure: nextTenure,
      PhoneService: nextDemographics?.PhoneService || "Yes",
      MultipleLines: nextDemographics?.MultipleLines || "No",
      OnlineSecurity: hasInternet ? nextSec : "No internet service",
      OnlineBackup: hasInternet ? (nextDemographics?.OnlineBackup || "No") : "No internet service",
      DeviceProtection: hasInternet ? (nextDemographics?.DeviceProtection || "No") : "No internet service",
      TechSupport: hasInternet ? nextTech : "No internet service",
      StreamingTV: hasInternet ? (nextDemographics?.StreamingTV || "No") : "No internet service",
      StreamingMovies: hasInternet ? (nextDemographics?.StreamingMovies || "No") : "No internet service",
      PaperlessBilling: nextDemographics?.PaperlessBilling || "Yes",
      MonthlyCharges: nextCharges,
      TotalCharges: nextDemographics?.TotalCharges ?? nextTenure * nextCharges,
      Contract: formatContractLabel(nextContract),
      PaymentMethod: nextPay,
      InternetService: nextInternet,
    };

    if (nextCustId && nextCustId !== "CUSTOM") {
      base.customerID = nextCustId;
    }
    if (customBehavior && !overrides.ignoreCustomBehavior) {
      base.usage_change_30d = Number(usageChangePct) / 100;
      base.avg_login_count_30 = Number(avgLogins);
      base.support_tickets_count_30 = Number(supportTickets);
    }
    return base;
  }

  async function runPrediction(payloadOverride = null, labelForHistory = null) {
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
      const customerData = payloadOverride || buildCustomerPayload();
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
      setSimResult(null);

      setPredictionHistory((prev) => [
        {
          id: customerData.customerID || `CUST_${10294 + prev.length}`,
          summary:
            labelForHistory ||
            `${customerData.tenure} mo · ${customerData.Contract} · $${Math.round(customerData.MonthlyCharges)}`,
          pct: Number(result.churn_percentage).toFixed(1),
          riskLevel: result.risk_level,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
        ...prev.slice(0, 14),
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

  async function runSimulation() {
    const API_URL = process.env.NEXT_PUBLIC_API_URL;
    if (!API_URL) return;

    setIsSimulating(true);
    setPredictionError(null);
    try {
      const customerData = buildCustomerPayload();
      const interventions = {
        Contract: simContract === "KEEP" ? null : simContract,
        TechSupport: simTechSupport && internetService !== "No" ? "Yes" : null,
        OnlineSecurity: simOnlineSecurity && internetService !== "No" ? "Yes" : null,
        PaymentMethod: simAutoPay ? "Bank transfer (automatic)" : null,
        discount_pct: Number(simDiscountPct),
      };

      const response = await fetch(`${API_URL}/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ customer: customerData, interventions }),
      });
      const raw = await response.text();
      if (!response.ok) throw new Error(`Simulation failed (${response.status}): ${raw}`);

      const data = JSON.parse(raw);
      setSimResult(data);
      notify(`Offer simulated: ${data.risk_delta_pct >= 0 ? "+" : ""}${data.risk_delta_pct} risk pts`);
    } catch (error) {
      setPredictionError(error.message);
      notify(error.message);
    } finally {
      setIsSimulating(false);
    }
  }

  async function runBatchScoring(customersList) {
    const API_URL = process.env.NEXT_PUBLIC_API_URL;
    if (!API_URL || !customersList.length) return;

    setIsBatchRunning(true);
    setPredictionError(null);
    try {
      const response = await fetch(`${API_URL}/predict/batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ customers: customersList.slice(0, 200) }),
      });
      const raw = await response.text();
      if (!response.ok) throw new Error(`Batch scoring failed (${response.status}): ${raw}`);
      const data = JSON.parse(raw);
      setBatchResult(data);
      notify(`Scored ${data.total} customers cleanly.`);
    } catch (error) {
      setPredictionError(error.message);
      notify(error.message);
    } finally {
      setIsBatchRunning(false);
    }
  }

  function handleCsvUpload(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const parsed = parseCsvRows(String(reader.result || ""));
      if (!parsed.length) {
        notify("Could not parse valid customer rows from CSV.");
        return;
      }
      runBatchScoring(parsed);
    };
    reader.readAsText(file);
  }

  function downloadBatchCsv() {
    if (!batchResult?.results?.length) return;
    const headers = [
      "customerID",
      "tenure",
      "Contract",
      "MonthlyCharges",
      "churn_percentage",
      "risk_level",
      "annual_revenue_at_risk",
      "top_action",
    ];
    const csvLines = [
      headers.join(","),
      ...batchResult.results.map((row) =>
        headers
          .map((h) => `"${String(row[h] ?? "").replace(/"/g, '""')}"`)
          .join(",")
      ),
    ];
    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "churniq-scored-cohort.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  function applyPreset(preset) {
    setSelectedCustomerId("CUSTOM");
    setLoadedDemographics(null);
    setTenure(preset.tenure);
    setCharges(preset.charges);
    setContract(preset.contract);
    setInternetService(preset.internetService);
    setTechSupport(preset.techSupport);
    setOnlineSecurity(preset.onlineSecurity);
    setPaymentMethod(preset.paymentMethod);
    setCustomBehavior(false);
    clearStalePrediction(false);

    const payload = buildCustomerPayload({
      tenure: preset.tenure,
      charges: preset.charges,
      contract: preset.contract,
      internetService: preset.internetService,
      techSupport: preset.techSupport,
      onlineSecurity: preset.onlineSecurity,
      paymentMethod: preset.paymentMethod,
      customerID: "CUSTOM",
      demographics: null,
      ignoreCustomBehavior: true,
    });
    runPrediction(payload, `${preset.tenure} mo · ${formatContractLabel(preset.contract)} · $${preset.charges}`);
  }

  function handleSelectRealCustomer(customerId) {
    if (customerId === "CUSTOM") {
      clearStalePrediction(true);
      return;
    }
    const found = sampleCustomers.find((c) => c.customerID === customerId);
    if (!found) return;

    const cKey = parseContractKey(found.Contract);
    setSelectedCustomerId(found.customerID);
    setLoadedDemographics(found);
    setTenure(Number(found.tenure));
    setCharges(Math.round(Number(found.MonthlyCharges)));
    setContract(cKey);
    setInternetService(found.InternetService);
    setTechSupport(found.TechSupport);
    setOnlineSecurity(found.OnlineSecurity);
    setPaymentMethod(found.PaymentMethod);
    setUsageChangePct(Math.round(Number(found.usage_change_30d || 0) * 100));
    setAvgLogins(Math.round(Number(found.avg_login_count_30 || 10)));
    setSupportTickets(Number(found.support_tickets_count_30 || 0));
    setCustomBehavior(false);

    const payload = buildCustomerPayload({
      tenure: Number(found.tenure),
      charges: Number(found.MonthlyCharges),
      contract: cKey,
      internetService: found.InternetService,
      techSupport: found.TechSupport,
      onlineSecurity: found.OnlineSecurity,
      paymentMethod: found.PaymentMethod,
      customerID: found.customerID,
      demographics: found,
      ignoreCustomBehavior: true,
    });
    runPrediction(payload, `${found.tenure} mo · ${found.Contract} · $${Math.round(found.MonthlyCharges)}`);
  }

  function resetPrediction() {
    setTenure(defaults.tenure);
    setCharges(defaults.charges);
    setContract(defaults.contract);
    setInternetService(defaults.internetService);
    setTechSupport(defaults.techSupport);
    setOnlineSecurity(defaults.onlineSecurity);
    setPaymentMethod(defaults.paymentMethod);
    setUsageChangePct(defaults.usageChangePct);
    setAvgLogins(defaults.avgLogins);
    setSupportTickets(defaults.supportTickets);
    setCustomBehavior(false);
    clearStalePrediction(true);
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
  const breakEvenProbPct = Math.min(100, (offerCost / Math.max(1, customerLtv)) * 100);
  const recommendedCutoff = breakEvenProbPct < 25 ? "0.25 (High-Recall Screening)" : "0.50 (High-Precision Targeting)";

  function renderControls() {
    return (
      <>
        <div className="preset-row">
          <div className="customer-loader">
            <span className="preset-label">Telco cohort:</span>
            <select
              aria-label="Load real Telco customer"
              value={selectedCustomerId}
              onChange={(e) => handleSelectRealCustomer(e.target.value)}
            >
              <option value="CUSTOM">Custom interactive profile</option>
              {sampleCustomers.map((c) => (
                <option key={c.customerID} value={c.customerID}>
                  {c.customerID} ({c.Contract}, {c.tenure}m, ${Math.round(c.MonthlyCharges)})
                </option>
              ))}
            </select>
          </div>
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
            onClick={() => runPrediction()}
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

          <div className="behavior-bar">
            <span className="preset-label">
              30-day behavioral signals ({customBehavior ? "custom telemetry overrides active" : "auto-estimated from cohort"})
            </span>
            <button
              type="button"
              className={`behavior-toggle ${customBehavior ? "active" : ""}`}
              onClick={() => {
                setCustomBehavior((prev) => !prev);
                clearStalePrediction(false);
              }}
            >
              {customBehavior ? "Using Custom Telemetry ✓" : "Edit Behavioral Signals"}
            </button>

            {customBehavior && (
              <div className="controls-behavior">
                <div className="control">
                  <label>
                    Usage trend (30d) <output>{usageChangePct > 0 ? `+${usageChangePct}` : usageChangePct}%</output>
                  </label>
                  <input
                    type="range"
                    min="-35"
                    max="10"
                    value={usageChangePct}
                    onChange={(e) => {
                      setUsageChangePct(Number(e.target.value));
                      clearStalePrediction(false);
                    }}
                  />
                </div>
                <div className="control">
                  <label>
                    Avg daily logins <output>{avgLogins}</output>/day
                  </label>
                  <input
                    type="range"
                    min="1"
                    max="25"
                    value={avgLogins}
                    onChange={(e) => {
                      setAvgLogins(Number(e.target.value));
                      clearStalePrediction(false);
                    }}
                  />
                </div>
                <div className="control">
                  <label>
                    Support tickets (30d) <output>{supportTickets}</output>
                  </label>
                  <input
                    type="range"
                    min="0"
                    max="8"
                    value={supportTickets}
                    onChange={(e) => {
                      setSupportTickets(Number(e.target.value));
                      clearStalePrediction(false);
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      </>
    );
  }

  function renderSimulatorPanel() {
    return (
      <div className="sim-panel">
        <div className="sim-head">
          <div>
            <span className="pill">What-If Retention Simulator</span>
          </div>
          <span>Test concrete retention offers &amp; measure annualized revenue saved</span>
        </div>

        <div className="sim-controls">
          <div className="control">
            <label>Contract offer</label>
            <select value={simContract} onChange={(e) => setSimContract(e.target.value)}>
              <option value="KEEP">Keep current ({formatContractLabel(contract)})</option>
              <option value="One year">Upgrade to One year</option>
              <option value="Two year">Upgrade to Two year</option>
            </select>
          </div>
          <div className="control">
            <label>Loyalty discount</label>
            <select value={simDiscountPct} onChange={(e) => setSimDiscountPct(Number(e.target.value))}>
              <option value={0}>No discount (0%)</option>
              <option value={10}>10% monthly discount</option>
              <option value={15}>15% monthly discount</option>
              <option value={20}>20% monthly discount</option>
            </select>
          </div>
          <button
            type="button"
            className="predict-btn"
            onClick={runSimulation}
            disabled={isSimulating}
          >
            {isSimulating ? "Simulating..." : "Simulate offer ROI →"}
          </button>

          <div className="sim-toggles">
            <button
              type="button"
              className={`sim-chip ${simTechSupport ? "selected" : ""}`}
              onClick={() => setSimTechSupport((v) => !v)}
            >
              {simTechSupport ? "✓ " : "+ "}Bundle Tech Support
            </button>
            <button
              type="button"
              className={`sim-chip ${simOnlineSecurity ? "selected" : ""}`}
              onClick={() => setSimOnlineSecurity((v) => !v)}
            >
              {simOnlineSecurity ? "✓ " : "+ "}Add Online Security
            </button>
            <button
              type="button"
              className={`sim-chip ${simAutoPay ? "selected" : ""}`}
              onClick={() => setSimAutoPay((v) => !v)}
            >
              {simAutoPay ? "✓ " : "+ "}Enroll Auto-Pay
            </button>
          </div>
        </div>

        {simResult && (
          <div className="sim-results">
            <div className="sim-stat">
              <small>Baseline risk</small>
              <strong className={`status-${simResult.baseline.risk_level}`}>
                {simResult.baseline.churn_percentage.toFixed(1)}%
              </strong>
            </div>
            <div className="sim-stat">
              <small>Post-offer risk</small>
              <strong className={`status-${simResult.simulated.risk_level}`}>
                {simResult.simulated.churn_percentage.toFixed(1)}%
              </strong>
            </div>
            <div className="sim-stat">
              <small>Risk change</small>
              <strong className={simResult.risk_delta_pct <= 0 ? "status-low" : "status-high"}>
                {simResult.risk_delta_pct > 0 ? `+${simResult.risk_delta_pct}` : simResult.risk_delta_pct} pts
              </strong>
            </div>
            <div className="sim-stat">
              <small>Expected annual saved</small>
              <strong className="status-low">${simResult.expected_annual_revenue_saved.toLocaleString()}</strong>
            </div>
          </div>
        )}
      </div>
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
              Predict customer churn with machine learning, explain the drivers
              behind every account, and simulate retention offers before customers leave.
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
                <b>{apiPrediction?.drivers?.[0]?.feature || "Contract"}</b>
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
                Generate a probability-based churn score from customer profile,
                service setup, and 30-day behavioral signals.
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
              <span className="pill">03 · Simulate &amp; Act</span>
              <h3>
                Turn risk into
                <br />
                retention ROI.
              </h3>
              <p>
                Simulate counterfactual offers and translate SHAP signals into
                revenue-saving interventions.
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
              The experience connects prediction, explainability and offer
              simulation into one simple flow.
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
              Load real Telco profiles, adjust 30-day behavioral signals,
              simulate retention offers, or score batches cleanly.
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
                    <h3>{activeCustomerId}</h3>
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
                      <button type="button" onClick={() => runPrediction()} disabled={isPredicting}>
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
                            Click <strong>Run prediction</strong> or load a real Telco customer above to compute live SHAP attributions.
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
                    {renderSimulatorPanel()}
                  </>
                )}

                {appTab === "predict" && (
                  <>
                    {renderControls()}
                    {renderSimulatorPanel()}
                  </>
                )}

                {appTab === "batch" && (
                  <div className="view-card">
                    <span className="pill">Batch Cohort Scoring</span>
                    <h4>Score customer cohorts at once</h4>
                    <p>
                      Upload a Telco-formatted CSV (up to 200 customers) or test instantly with 10 real accounts from the dataset.
                    </p>
                    <div className="batch-actions">
                      <button
                        type="button"
                        className="predict-btn"
                        disabled={isBatchRunning || !sampleCustomers.length}
                        onClick={() => runBatchScoring(sampleCustomers.slice(0, 10))}
                      >
                        {isBatchRunning ? "Scoring cohort..." : "Score 10-customer sample →"}
                      </button>
                      <label className="batch-file">
                        Upload CSV:{" "}
                        <input type="file" accept=".csv" onChange={handleCsvUpload} />
                      </label>
                      {batchResult?.results?.length > 0 && (
                        <button type="button" className="clear-btn" onClick={downloadBatchCsv}>
                          Download Scored CSV
                        </button>
                      )}
                    </div>

                    {batchResult && (
                      <>
                        <div className="batch-kpis">
                          <div className="sim-stat">
                            <small>Customers scored</small>
                            <strong>{batchResult.total}</strong>
                          </div>
                          <div className="sim-stat">
                            <small>High risk</small>
                            <strong className="status-high">{batchResult.risk_counts.high}</strong>
                          </div>
                          <div className="sim-stat">
                            <small>Medium risk</small>
                            <strong className="status-medium">{batchResult.risk_counts.medium}</strong>
                          </div>
                          <div className="sim-stat">
                            <small>Low risk</small>
                            <strong className="status-low">{batchResult.risk_counts.low}</strong>
                          </div>
                          <div className="sim-stat">
                            <small>Annual rev at risk</small>
                            <strong className="status-high">
                              ${batchResult.total_annual_revenue_at_risk.toLocaleString()}
                            </strong>
                          </div>
                        </div>

                        <div className="batch-table-wrap">
                          <table className="batch-table">
                            <thead>
                              <tr>
                                <th>Customer</th>
                                <th>Contract</th>
                                <th>Tenure</th>
                                <th>Churn %</th>
                                <th>Risk</th>
                                <th>Rev at Risk</th>
                                <th>Top Action</th>
                              </tr>
                            </thead>
                            <tbody>
                              {batchResult.results.slice(0, 15).map((row) => (
                                <tr key={row.customerID}>
                                  <td>{row.customerID}</td>
                                  <td>{row.Contract}</td>
                                  <td>{row.tenure} mo</td>
                                  <td>{row.churn_percentage.toFixed(1)}%</td>
                                  <td className={`status-${row.risk_level}`}>{row.risk_level}</td>
                                  <td>${row.annual_revenue_at_risk.toLocaleString()}</td>
                                  <td>{row.top_action}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </>
                    )}
                  </div>
                )}

                {appTab === "analytics" && (
                  <div className="view-card">
                    <span className="pill">Analytics · Telco Dataset ({analyticsData.total_customers.toLocaleString()} customers)</span>
                    <h4>Cohort risk &amp; global model drivers</h4>
                    <p>
                      Baseline dataset churn is <strong>{analyticsData.overall_churn_rate.toFixed(1)}%</strong>, putting{" "}
                      <strong>${Math.round(analyticsData.monthly_revenue_at_risk).toLocaleString()}/mo</strong> (
                      <strong>${Math.round(analyticsData.annual_revenue_at_risk).toLocaleString()}/yr</strong>) at risk.
                    </p>

                    <div className="analytics-grid">
                      <div className="analytics-card">
                        <h5>Churn rate by contract</h5>
                        <div className="mini-bars">
                          {analyticsData.contracts.map((row) => (
                            <div key={row.contract}>
                              <span>{row.contract}</span>
                              <i>
                                <em style={{ width: `${Math.min(100, Math.max(8, (row.churn_rate / 50) * 100))}%` }} />
                              </i>
                              <b>{row.churn_rate.toFixed(1)}%</b>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="analytics-card">
                        <h5>Churn rate by tenure band</h5>
                        <div className="mini-bars">
                          {analyticsData.tenure_cohorts.map((row) => (
                            <div key={row.cohort}>
                              <span>{row.cohort}</span>
                              <i>
                                <em style={{ width: `${Math.min(100, Math.max(8, (row.churn_rate / 50) * 100))}%` }} />
                              </i>
                              <b>{row.churn_rate.toFixed(1)}%</b>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="analytics-card">
                        <h5>Churn by internet service</h5>
                        <div className="mini-bars">
                          {analyticsData.internet_services.map((row) => (
                            <div key={row.service}>
                              <span>{row.service}</span>
                              <i>
                                <em style={{ width: `${Math.min(100, Math.max(8, (row.churn_rate / 50) * 100))}%` }} />
                              </i>
                              <b>{row.churn_rate.toFixed(1)}%</b>
                            </div>
                          ))}
                        </div>
                      </div>

                      <div className="analytics-card">
                        <h5>Global Random Forest drivers</h5>
                        <div className="mini-bars">
                          {analyticsData.top_model_drivers.map((row) => (
                            <div key={row.feature}>
                              <span>{row.feature}</span>
                              <i>
                                <em style={{ width: `${Math.min(100, Math.max(10, row.importance_pct * 5))}%` }} />
                              </i>
                              <b>{row.importance_pct.toFixed(1)}%</b>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>

                    <div className="roi-box">
                      <span className="pill">Cost-Benefit Threshold Optimizer</span>
                      <div className="roi-sliders">
                        <div className="control">
                          <label>
                            Retention offer cost <output>${offerCost}</output>
                          </label>
                          <input
                            type="range"
                            min="10"
                            max="150"
                            value={offerCost}
                            onChange={(e) => setOfferCost(Number(e.target.value))}
                          />
                        </div>
                        <div className="control">
                          <label>
                            Customer annual LTV <output>${customerLtv}</output>
                          </label>
                          <input
                            type="range"
                            min="300"
                            max="2400"
                            step="50"
                            value={customerLtv}
                            onChange={(e) => setCustomerLtv(Number(e.target.value))}
                          />
                        </div>
                      </div>
                      <div className="roi-summary">
                        <span>
                          Break-even churn probability: <b>{breakEvenProbPct.toFixed(1)}%</b>
                        </span>
                        <span>
                          Recommended action cutoff: <b>{recommendedCutoff}</b>
                        </span>
                      </div>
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
                          Top 5 TreeExplainer feature contributions computed for {activeCustomerId}:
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
                    <div className="history-head">
                      <div>
                        <span className="pill">Persistent Session History</span>
                        <h4>Recent live assessments</h4>
                      </div>
                      {predictionHistory.length > 0 && (
                        <button
                          type="button"
                          className="clear-btn"
                          onClick={() => {
                            setPredictionHistory([]);
                            notify("Session history cleared.");
                          }}
                        >
                          Clear history
                        </button>
                      )}
                    </div>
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
                        No live predictions recorded yet. Click <strong>Run prediction</strong> or load a Telco account
                        to log assessments locally.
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
          <p>Explore risk. Understand the why. Simulate the save.</p>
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
