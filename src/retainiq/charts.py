"""Chart specifications computed from held-out customer data."""
import pandas as pd

from retainiq import model as M
from retainiq import tools
from retainiq.config import TARGET

ALLOWED_CHARTS = (
    "risk_band_distribution",
    "top_customer_scores",
    "churn_rate_by_feature",
)
ALLOWED_FEATURES = ("eqpdays", "mou_Mean", "rev_Mean")
FEATURE_LABELS = {
    "eqpdays": "Handset age (days)",
    "mou_Mean": "Avg minutes of use",
    "rev_Mean": "Avg monthly revenue ($)",
}


def _spec(
    chart: str,
    title: str,
    x: list,
    y: list,
    x_label: str,
    y_label: str,
    note: str,
) -> dict:
    return {
        "chart": chart,
        "kind": "bar",
        "title": title,
        "x": x,
        "y": y,
        "x_label": x_label,
        "y_label": y_label,
        "note": note,
    }


def build_chart(
    chart: str,
    feature: str | None = None,
    limit: int = 10,
) -> dict:
    """Return a chart spec computed from the data. Never raises for bad input."""
    if not isinstance(chart, str) or chart not in ALLOWED_CHARTS:
        return {
            "error": f"unknown chart: {chart}",
            "allowed": list(ALLOWED_CHARTS),
        }

    if chart == "risk_band_distribution":
        scored = tools._scored_customers()
        counts = scored["band"].value_counts()
        return _spec(
            chart,
            "Customers in this sample by risk band",
            list(M.ALL_BAND_NAMES),
            [int(counts.get(band, 0)) for band in M.ALL_BAND_NAMES],
            "Risk band",
            "Customers in this sample",
            "Counts describe customers in this sample, not the real population.",
        )

    if chart == "top_customer_scores":
        if isinstance(limit, bool) or not isinstance(limit, int):
            return {"error": "limit must be an integer"}
        result = tools.list_top_risk_customers(limit=min(max(limit, 1), 20))
        if "error" in result:
            return result
        customers = result["customers"]
        return _spec(
            chart,
            "Top customer risk scores in this sample",
            [int(customer["customer_id"]) for customer in customers],
            [float(customer["risk_score"]) for customer in customers],
            "Customer ID",
            "Risk score (ranking, not probability)",
            result["note"],
        )

    if not isinstance(feature, str) or feature not in ALLOWED_FEATURES:
        return {
            "error": f"unknown or missing feature: {feature}",
            "allowed": list(ALLOWED_FEATURES),
        }

    _, _, df, _, heldout_indices = tools._state()
    heldout = df.loc[sorted(heldout_indices), [feature, TARGET]].dropna()
    if heldout.empty:
        return {"error": f"no held-out values available for {FEATURE_LABELS[feature]}"}

    bins = pd.qcut(heldout[feature], q=5, duplicates="drop")
    grouped = heldout.groupby(bins, observed=True)[TARGET].mean()
    if grouped.empty:
        return {
            "error": (
                f"cannot form quantile bins for {FEATURE_LABELS[feature]} "
                "in the held-out sample"
            )
        }

    labels = [
        f"{interval.left:g} to {interval.right:g}"
        for interval in grouped.index
    ]
    rates = [round(float(rate) * 100, 2) for rate in grouped]
    return _spec(
        chart,
        f"Observed churn by {FEATURE_LABELS[feature]} in this sample",
        labels,
        rates,
        f"{FEATURE_LABELS[feature]} quantile",
        "Observed churn (%)",
        (
            "Observed association, not cause. Rates are for customers in this "
            "balanced 50% churn sample with observed feature values."
        ),
    )
