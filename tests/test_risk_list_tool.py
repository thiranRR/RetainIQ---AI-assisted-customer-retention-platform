import numpy as np
import pandas as pd
import pytest

from retainiq import tools


@pytest.fixture(autouse=True)
def clear_scored_customer_cache():
    tools._scored_customers.cache_clear()
    yield
    tools._scored_customers.cache_clear()


@pytest.fixture
def fake_scored_customers(monkeypatch):
    customers = [
        {
            "customer_id": 1000 + index,
            "risk_score": 0.99 - index * 0.02,
            "band": tools.VALID_RISK_BANDS[index % len(tools.VALID_RISK_BANDS)],
        }
        for index in range(25)
    ]
    monkeypatch.setattr(
        tools, "_scored_customers", lambda: pd.DataFrame(customers)
    )
    return customers


def test_limit_is_clamped_and_non_int_is_rejected(fake_scored_customers):
    assert tools.list_top_risk_customers(limit=0)["count"] == 1
    assert tools.list_top_risk_customers(limit=100)["count"] == 20
    assert tools.list_top_risk_customers(limit="ten") == {
        "error": "limit must be an integer"
    }


def test_unknown_band_returns_valid_bands(fake_scored_customers):
    result = tools.list_top_risk_customers(band="not a band")

    assert result["error"] == "unknown risk band: not a band"
    assert result["valid_bands"] == tools.VALID_RISK_BANDS


def test_customers_are_sorted_and_have_exact_fields(fake_scored_customers):
    result = tools.list_top_risk_customers()

    scores = [customer["risk_score"] for customer in result["customers"]]
    assert scores == sorted(scores, reverse=True)
    assert all(
        set(customer) == {"customer_id", "risk_score", "band"}
        for customer in result["customers"]
    )
    assert result["count"] == len(result["customers"])
    assert result["note"] == "Scores are rankings, not calibrated probabilities."


def test_valid_band_filters_results(fake_scored_customers):
    band = tools.VALID_RISK_BANDS[1]

    result = tools.list_top_risk_customers(band=band)

    assert result["count"] > 0
    assert all(customer["band"] == band for customer in result["customers"])


def test_agent_registers_list_tool_and_ranking_prompt():
    from retainiq import agent

    assert tools.list_top_risk_customers in agent.config.tools
    assert (
        "For questions asking to rank customers by churn risk, "
        "use list_top_risk_customers."
    ) in agent.SYSTEM


def test_score_customer_and_list_share_cached_scores(monkeypatch):
    class FakeModel:
        calls = 0

        def predict_proba(self, features):
            self.calls += 1
            probabilities = np.array([0.9, 0.65, 0.2])
            return np.column_stack((1 - probabilities, probabilities))

    model = FakeModel()
    metadata = {"band_thresholds": [0.8, 0.6, 0.3]}
    customers = pd.DataFrame(
        {"Customer_ID": [200, 201, 202]},
        index=[0, 1, 2],
    )
    features = pd.DataFrame({"feature": [1, 2, 3]}, index=[0, 1, 2])
    monkeypatch.setattr(
        tools, "_state", lambda: (model, metadata, customers, features, {0, 1, 2})
    )

    individual = tools.score_customer(200)
    listed = tools.list_top_risk_customers()

    assert model.calls == 1
    assert listed["customers"][0]["customer_id"] == individual["customer_id"]
    assert listed["customers"][0]["risk_score"] == individual["risk_score"]
