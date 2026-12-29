import numpy as np
import pandas as pd
import pytest

from retainiq.config import DATA_DIR, DEMO, MODEL_DIR, SENSITIVE
from retainiq.features import add_features, model_frame

BASE = dict(eqpdays=400, months=20, avg3mou=80, avg6mou=100, avg3qty=40, avg6qty=50,
            avg3rev=45, avg6rev=50, drop_blk_Mean=2, attempt_Mean=50, complete_Mean=45,
            custcare_Mean=0, ovrrev_Mean=0, rev_Mean=50, mou_Mean=100, hnd_price=30,
            Customer_ID=1, churn=1, ethnic="N", area="X", prizm_social_one="S")


def test_features_values():
    d = add_features(pd.DataFrame([BASE]))
    r = d.iloc[0]
    assert r.old_handset_300 == 1
    assert r.usage_ratio == pytest.approx(0.8)
    assert r.usage_below_80 == 0
    assert r.cheap_handset == 1
    assert r.care_any == 0


def test_zero_denominators_become_nan():
    d = add_features(pd.DataFrame([{**BASE, "avg6mou": 0, "attempt_Mean": 0}]))
    assert np.isnan(d.iloc[0].usage_ratio) and np.isnan(d.iloc[0].fail_rate)


def test_feature_notes_match_dataset_overview():
    from retainiq.tools import FEATURE_NOTES

    assert FEATURE_NOTES["uniqsubs"] == "Number of unique subscribers in the household."
    assert FEATURE_NOTES["change_mou"] == (
        "Percentage change in monthly minutes of use compared with the previous three-month average."
    )
    assert FEATURE_NOTES["change_rev"] == (
        "Percentage change in monthly revenue compared with the previous three-month average."
    )


def test_model_frame_drops_sensitive_and_ids():
    X, y = model_frame(pd.DataFrame([BASE]))
    for c in SENSITIVE + ["churn", "Customer_ID"]:
        assert c not in X.columns
    assert y.iloc[0] == 1


def test_api_health_and_breakeven():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    health = c.get("/health")
    assert health.status_code == 200
    assert health.json()["demo"] is DEMO
    r = c.post("/breakeven", json={"chance_of_leaving": 0.05, "monthly_revenue": 50, "months_protected": 6})
    assert r.status_code == 200 and r.json()["can_break_even"] in (True, False)
    assert c.post("/breakeven", json={"chance_of_leaving": 0, "monthly_revenue": 50, "months_protected": 6}).status_code == 422


def test_ask_missing_api_key_returns_503(monkeypatch):
    from fastapi.testclient import TestClient
    import api.main as api_main
    from retainiq import agent

    client_calls = []

    def missing_key():
        client_calls.append(None)
        raise ValueError("API key is missing")

    monkeypatch.setattr(agent, "_client", None)
    monkeypatch.setattr(agent.genai, "Client", missing_key)
    response = TestClient(api_main.app).post(
        "/ask", json={"question": "Can the AI send an offer by itself?"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "AI service is not configured."
    assert len(client_calls) == 1


def test_ask_unexpected_value_error_remains_500(monkeypatch):
    from fastapi.testclient import TestClient
    import api.main as api_main

    def tool_failure(_question):
        raise ValueError("invalid tool value")

    monkeypatch.setattr(api_main, "ask_with_trace", tool_failure)
    response = TestClient(
        api_main.app, raise_server_exceptions=False
    ).post("/ask", json={"question": "Can the AI send an offer by itself?"})
    assert response.status_code == 500
    assert "AI service is not configured." not in response.text


def test_ask_gemini_bad_key_error_returns_generic_503(monkeypatch):
    from fastapi.testclient import TestClient
    import api.main as api_main

    def gemini_failure(_question):
        raise api_main.genai_errors.APIError(
            400, {"error": "sensitive key details"}
        )

    monkeypatch.setattr(api_main, "ask_with_trace", gemini_failure)
    response = TestClient(api_main.app).post(
        "/ask", json={"question": "Can the AI send an offer by itself?"}
    )
    assert response.status_code == 503
    assert response.json()["detail"] == "AI service is temporarily unavailable."
    assert "sensitive key details" not in response.text


def test_score_endpoint_if_model_trained():
    if not (MODEL_DIR / "churn_model.joblib").exists():
        pytest.skip("train the model first: python scripts/train.py")
    from fastapi.testclient import TestClient
    from api.main import app
    from retainiq.features import load_data
    row = load_data(DATA_DIR).iloc[0].where(lambda s: s.notna(), None).to_dict()
    row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    r = TestClient(app).post("/score", json=row)
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["risk_score"] <= 1 and len(j["top_drivers"]) == 5
    for sens in ("ethnic", "area", "prizm_social_one"):
        assert all(d["column"] != sens for d in j["top_drivers"])
