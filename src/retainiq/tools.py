"""Agent tools. The LLM sees each function's name, type hints and docstring."""
from functools import lru_cache

from retainiq import config
from retainiq import model as M
from retainiq.explain import top_drivers
from retainiq.features import load_data, model_frame
from retainiq.rag_pipeline import retrieve_parents
from retainiq.rules import MessagePlan, breakeven_save_rate, is_eligible
import pandas as pd

BAND_REAL_CHANCE = {M.BAND_NAMES[0]: 0.081, M.BAND_NAMES[1]: 0.040, M.BAND_NAMES[2]: 0.025}
VALID_RISK_BANDS = list(M.ALL_BAND_NAMES)

FEATURE_NOTES = {
    "change_mou": "Percentage change in monthly minutes of use compared with the previous three-month average.",
    "change_rev": "Percentage change in monthly revenue compared with the previous three-month average.",
    "mou_Mean": "Average minutes of use.",
    "rev_Mean": "Average monthly revenue.",
    "rev_per_min": "Revenue per minute used, calculated from rev_Mean divided by mou_Mean.",
    "uniqsubs": "Number of unique subscribers in the household.",
    "eqpdays": "Days since the current handset was issued.",
    "months": "Customer tenure in months.",
    "hnd_price": "Handset price.",
    "avg3mou": "Average minutes of use over the last 3 months.",
    "avg6mou": "Average minutes of use over the last 6 months.",
    "totmrc_Mean": "Average monthly recurring charge.",
}


@lru_cache(maxsize=1)
def _state():
    """Load model and data once. Only held-out (test) customers are usable."""
    model, meta = M.load(config.MODEL_DIR)
    df = load_data(config.DATA_DIR)
    X, y = model_frame(df)
    _, idx_te = M.split_indices(y)
    return model, meta, df, X, set(idx_te)


def _find(customer_id: int):
    """Return the row index for a customer, or None if unknown or not a held-out customer."""
    _, _, df, _, idx_te = _state()
    matches = df.index[df["Customer_ID"] == customer_id]
    if len(matches) == 0:
        return None

    idx = matches[0]
    return idx if idx in idx_te else None


@lru_cache(maxsize=1)
def _scored_customers():
    """Compute held-out customer scores once for risk lookup tools."""
    model, meta, df, X, idx_te = _state()
    indices = sorted(idx_te)
    scores = model.predict_proba(X.loc[indices])[:, 1]
    return pd.DataFrame(
        {
            "customer_id": df.loc[indices, "Customer_ID"].to_numpy(),
            "risk_score": scores,
            "band": [
                M.risk_band(score, meta["band_thresholds"])
                for score in scores
            ],
        },
        index=indices,
    )


def score_customer(customer_id: int) -> dict:
    """Get one customer's churn risk score and band for individual risk questions."""
    matches = _scored_customers()
    matches = matches[matches["customer_id"] == customer_id]
    if matches.empty:
        return {"error": "customer not found among held-out customers"}

    row = matches.iloc[0]

    return {
        "customer_id": customer_id,
        "risk_score": round(float(row["risk_score"]), 4),
        "risk_band": row["band"],
        "note": "ranking, not a probability",
    }


def list_top_risk_customers(limit: int = 10, band: str | None = None) -> dict:
    """List the customers with the highest churn risk ranking.

    Use for questions like "which customers are most likely to leave".
    Read-only: returns only customer_id, risk_score and band.
    limit is 1-20 (default 10). band optionally filters to one risk band.
    """
    if isinstance(limit, bool) or not isinstance(limit, int):
        return {"error": "limit must be an integer"}
    limit = min(max(limit, 1), 20)

    if band is not None and band not in VALID_RISK_BANDS:
        return {
            "error": f"unknown risk band: {band}",
            "valid_bands": list(VALID_RISK_BANDS),
        }

    scored = _scored_customers()
    if band is not None:
        scored = scored[scored["band"] == band]
    scored = scored.sort_values("risk_score", ascending=False, kind="stable").head(limit)
    customers = [
        {
            "customer_id": int(row["customer_id"]),
            "risk_score": round(float(row["risk_score"]), 4),
            "band": row["band"],
        }
        for _, row in scored.iterrows()
    ]
    return {
        "customers": customers,
        "count": len(customers),
        "note": "Scores are rankings, not calibrated probabilities.",
    }


def explain_drivers(customer_id: int) -> dict:
    idx = _find(customer_id)
    if idx is None:
        return {"error": "customer not found among held-out customers"}

    model, _, _, X, _ = _state()
    drivers = top_drivers(model, X.loc[[idx]], k=5)
    return {
        "customer_id": customer_id,
        "drivers": [
            {
                **driver,
                "description": FEATURE_NOTES.get(driver["column"], ""),
                "missing": driver["value"] is None,
            }
            for driver in drivers
        ],
        "note": "SHAP describes the model, not causes.",
    }


DEFAULT_MONTHS_PROTECTED = 6


def estimate_breakeven(
    customer_id: int,
    months_protected: int | None = None,
) -> dict:
    """Estimate break-even save rate for this customer.

    months_protected: how long a saved customer is expected to stay.
    Leave unset unless the user states a horizon. If unset, 6 months is
    used and reported under "assumed". Never choose a value yourself.
    """
    assumed = {}
    if months_protected is None:
        months_protected = DEFAULT_MONTHS_PROTECTED
        assumed = {
            "months_protected": months_protected,
            "note": "default used; user did not specify",
        }

    if (
        isinstance(months_protected, bool)
        or not isinstance(months_protected, int)
        or months_protected <= 0
    ):
        return {"error": "months_protected must be a positive integer"}

    idx = _find(customer_id)
    if idx is None:
        return {"error": "customer not found among held-out customers"}

    model, meta, df, X, _ = _state()
    p = float(model.predict_proba(X.loc[[idx]])[0, 1])
    band = M.risk_band(p, meta["band_thresholds"])
    chance = BAND_REAL_CHANCE.get(band)

    if chance is None:
        return {
            "customer_id": customer_id,
            "risk_band": band,
            "assumptions": {"months_protected": months_protected},
            "assumed": assumed,
            "note": "No priority action: customer is below the top 5%.",
        }

    revenue = df.loc[idx, "rev_Mean"]
    if pd.isna(revenue):
        return {"error": "monthly revenue unavailable for this customer"}

    plan = MessagePlan()
    monthly_revenue = max(float(revenue), 1.0)
    rate = breakeven_save_rate(chance, monthly_revenue, months_protected, plan)

    return {
        "customer_id": customer_id,
        "risk_band": band,
        "required_save_rate": round(rate, 4),
        "can_break_even": rate <= 1,
        "assumptions": {
            "monthly_revenue": round(monthly_revenue, 2),
            "months_protected": months_protected,
            "contribution_margin": plan.contribution_margin,
            "cost_per_contact": round(plan.cost_per_contact, 2),
        },
        "assumed": assumed,
    }

def check_eligibility(customer_id: int,
                      budget_left: float | None = None,
                      contact_consent: bool | None = None,
                      contacted_recently: bool | None = None) -> dict:
    """... Each of budget_left, contact_consent and contacted_recently must be stated by the user. Never guess them."""
    if _find(customer_id) is None:
        return {"error": "customer not found among held-out customers"}

    if budget_left is None or contact_consent is None or  contacted_recently is None:
        missing = [
            name
            for name, value in {
                "budget_left": budget_left,
                "contact_consent": contact_consent,
                "contacted_recently": contacted_recently,
            }.items()
            if value is None
        ]
        return {
            "error": f"missing required inputs: {', '.join(missing)}",
            "missing": missing,
        }

    if budget_left < 0:
        return {"error": "budget_left must be >= 0"}

    eligible, reason = is_eligible(
        {},
        budget_left,
        MessagePlan(),
        contact_consent=contact_consent,
        contacted_recently=contacted_recently,
    )
    return {
        "customer_id": customer_id,
        "eligible": eligible,
        "reason": reason,
        "approval_required" : True,
        "inputs_used": {
            "budget_left": budget_left,
            "contact_consent": contact_consent,
            "contacted_recently": contacted_recently,
        },
    }

def search_policy(question: str) -> list[dict]:
    documents = retrieve_parents(question)
    return [
        {"source": document["source"], "text": document["text"]}
        for document in documents
    ]