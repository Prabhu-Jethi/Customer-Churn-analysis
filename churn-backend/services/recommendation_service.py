def _risk_priority(probability: float) -> str:
    if probability >= 0.60:
        return "Critical"
    if probability >= 0.50:
        return "High"
    if probability >= 0.25:
        return "Medium"
    return "Low"


_PROFILE_RULES = [
    (
        "Contract",
        lambda d: d.get("Contract") == "Month-to-month",
        "Offer a discounted one-year or two-year contract.",
        "Month-to-month customers generally have lower contractual commitment.",
    ),
    (
        "Support",
        lambda d: d.get("TechSupport") == "No",
        "Offer technical support or a complimentary support trial.",
        "Providing support can improve customer experience and retention.",
    ),
    (
        "Security",
        lambda d: d.get("OnlineSecurity") == "No",
        "Offer an online security add-on or bundled security plan.",
        "Additional services can increase product value and engagement.",
    ),
    (
        "Payment",
        lambda d: d.get("PaymentMethod") == "Electronic check",
        "Encourage automatic payment enrollment with an incentive.",
        "Automatic payment can improve payment continuity.",
    ),
    (
        "Early Retention",
        lambda d: d.get("tenure", 0) <= 12,
        "Launch an early-tenure retention campaign.",
        "The customer has relatively short tenure.",
    ),
    (
        "Pricing",
        lambda d: d.get("MonthlyCharges", 0) >= 80,
        "Review the customer's current plan and offer a suitable bundled package.",
        "The customer's monthly charges are relatively high.",
    ),
]

_DRIVER_ACTION_MAP = {
    "Contract": "Propose a discounted 1-year or 2-year commitment to lock in retention.",
    "Internet Service": "Audit fiber service quality and bundle reliability perks.",
    "Payment Method": "Incentivize switching from electronic check to automatic billing.",
    "Usage trend (30d vs 90d)": "Trigger a personalized feature-adoption outreach sequence.",
    "Login trend (30d vs 90d)": "Launch a proactive check-in to restore daily login cadence.",
    "Customer tenure": "Assign onboarding concierge during early subscription months.",
    "Monthly charges": "Present a loyalty discount or right-sized value bundle.",
    "Support tickets (30d)": "Escalate open issues immediately to senior support.",
}


def _collect_behavior_actions(customer_data: dict) -> list[dict]:
    actions = []
    usage_change = float(customer_data.get("usage_change_30d", 0.0))
    if usage_change <= -0.05:
        drop_pct = abs(usage_change) * 100.0
        actions.append({
            "category": "Engagement",
            "action": "Send a targeted re-engagement email or customized onboarding.",
            "reason": f"Customer feature usage dropped by {drop_pct:.1f}% over the last 30 days.",
        })

    support_tickets = int(customer_data.get("support_tickets_count_30", 0))
    if support_tickets >= 2:
        actions.append({
            "category": "Support",
            "action": "Route immediately to a senior technical support specialist.",
            "reason": f"Customer filed {support_tickets} support tickets in the last 30 days.",
        })

    avg_logins = float(customer_data.get("avg_login_count_30", 12.0))
    if avg_logins <= 7.0:
        actions.append({
            "category": "Retention",
            "action": "Trigger a proactive customer success check-in campaign.",
            "reason": f"Recent login frequency declined to {avg_logins:.1f} average daily logins.",
        })
    return actions


def _driver_led_action(drivers: list[dict] | None) -> dict | None:
    if not drivers:
        return None
    top_risk = next((d for d in drivers if d.get("direction") == "increases_risk"), None)
    if not top_risk:
        return None

    feature = top_risk.get("feature", "")
    display = top_risk.get("display_name", feature)
    impact = float(top_risk.get("impact", 0.0))
    action = _DRIVER_ACTION_MAP.get(
        feature,
        f"Address {display.lower()} friction with targeted retention outreach.",
    )
    return {
        "category": "SHAP Primary Driver",
        "action": action,
        "reason": f"Top SHAP risk driver for this customer: {display} (+{impact:.2f} impact).",
    }


def generate_recommendations(customer_data, probability, drivers):
    """Generate closed-loop retention recommendations informed by risk score, profile, and SHAP."""
    priority = _risk_priority(probability)
    recommendations = [
        {"category": category, "action": action, "reason": reason}
        for category, predicate, action, reason in _PROFILE_RULES
        if predicate(customer_data)
    ]
    recommendations.extend(_collect_behavior_actions(customer_data))

    driver_insight = _driver_led_action(drivers)
    if driver_insight:
        recommendations.insert(0, driver_insight)

    if probability >= 0.60:
        recommendations.insert(0, {
            "category": "Priority",
            "action": "Prioritize this customer for immediate retention outreach.",
            "reason": f"Predicted churn probability is {probability * 100:.1f}%.",
        })
    elif probability >= 0.50:
        recommendations.insert(0, {
            "category": "Priority",
            "action": "Include this customer in a targeted retention campaign.",
            "reason": f"Predicted churn probability is {probability * 100:.1f}%.",
        })
    elif probability < 0.25:
        recommendations.append({
            "category": "Engagement",
            "action": "Continue normal customer engagement and monitor future risk.",
            "reason": "Current predicted churn probability is relatively low.",
        })

    return {
        "priority": priority,
        "actions": recommendations,
    }
