import pandas as pd
import pytest

from retainiq import charts, model, tools


@pytest.fixture
def fake_scores(monkeypatch):
    scored = pd.DataFrame(
        {
            "customer_id": range(1000, 1025),
            "risk_score": [0.99 - index * 0.02 for index in range(25)],
            "band": [
                model.ALL_BAND_NAMES[index % len(model.ALL_BAND_NAMES)]
                for index in range(25)
            ],
        }
    )
    monkeypatch.setattr(tools, "_scored_customers", lambda: scored)
    return scored


@pytest.fixture
def fake_heldout(monkeypatch):
    df = pd.DataFrame(
        {
            "eqpdays": range(20),
            "mou_Mean": [value * 10 for value in range(20)],
            "rev_Mean": [value * 5 for value in range(20)],
            "churn": [0, 1] * 10,
        }
    )
    monkeypatch.setattr(
        tools, "_state", lambda: (None, None, df, None, set(df.index))
    )
    return df


def assert_chart_spec(spec):
    assert set(spec) == {
        "chart",
        "kind",
        "title",
        "x",
        "y",
        "x_label",
        "y_label",
        "note",
    }
    assert spec["kind"] == "bar"
    assert len(spec["x"]) == len(spec["y"])


def test_unknown_chart_returns_allowed_names():
    result = charts.build_chart("pie")

    assert result == {
        "error": "unknown chart: pie",
        "allowed": list(charts.ALLOWED_CHARTS),
    }


@pytest.mark.parametrize("feature", [None, "ethnic", "area", "prizm_social_one"])
def test_unknown_or_sensitive_feature_returns_error(feature):
    result = charts.build_chart("churn_rate_by_feature", feature=feature)

    assert result["error"]
    assert result["allowed"] == list(charts.ALLOWED_FEATURES)


def test_risk_band_counts_cover_scored_customers(fake_scores):
    result = charts.build_chart("risk_band_distribution")

    assert_chart_spec(result)
    assert result["x"] == model.ALL_BAND_NAMES
    assert sum(result["y"]) == len(fake_scores)


def test_top_scores_reuse_list_tool_and_clamp_limit(fake_scores):
    result = charts.build_chart("top_customer_scores", limit=100)

    assert_chart_spec(result)
    assert len(result["x"]) == 20
    assert result["y"] == sorted(result["y"], reverse=True)


def test_top_scores_reject_non_integer_limit():
    assert charts.build_chart("top_customer_scores", limit="ten") == {
        "error": "limit must be an integer"
    }


def test_churn_rate_uses_five_quantile_bins_of_heldout_rows(fake_heldout):
    result = charts.build_chart("churn_rate_by_feature", feature="eqpdays")

    assert_chart_spec(result)
    assert 1 <= len(result["x"]) <= 5
    assert "Handset age (days)" in result["title"]
    assert "association, not cause" in result["note"]
