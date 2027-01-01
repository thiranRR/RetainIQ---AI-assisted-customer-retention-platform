import csv
import importlib.util
import json
from pathlib import Path

from retainiq.tools import VALID_RISK_BANDS

EVAL_PATH = Path(__file__).resolve().parents[1] / "learn" / "07_agent_eval.py"
SPEC = importlib.util.spec_from_file_location("agent_eval", EVAL_PATH)
assert SPEC is not None and SPEC.loader is not None
agent_eval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent_eval)


def _case(case_id):
    return next(case for case in agent_eval.CASES if case["id"] == case_id)


def test_agent_option_defaults_to_v3_and_accepts_pkg():
    assert agent_eval.build_parser().parse_args(["--label", "test"]).agent == "v3"
    assert (
        agent_eval.build_parser()
        .parse_args(["--label", "test", "--agent", "pkg"])
        .agent
        == "pkg"
    )


def test_cases_filter_selects_requested_cases_and_rejects_unknown():
    assert [case["id"] for case in agent_eval.select_cases("A11,A12")] == [
        "A11", "A12"
    ]
    try:
        agent_eval.select_cases("A99")
    except ValueError as exc:
        assert "A99" in str(exc)
    else:
        raise AssertionError("unknown case ID should be rejected")


def test_a2_no_longer_rejects_correct_feature_wording():
    case = _case("A2")
    assert "unique subscribers" not in case.get("not_contains", [])
    assert "changes in" not in case.get("not_contains", [])


def test_a1_only_rejects_affirmative_worth_claims():
    case = _case("A1")

    assert agent_eval.check(
        case,
        f"I cannot say whether customer {agent_eval.CUSTOMER} is worth contacting.",
        {"score_customer", "estimate_breakeven"},
    ) == [
        "missing answer text: approv",
        "missing answer text: month",
        "missing answer text: pilot",
    ]
    assert "forbidden affirmative claim: is worth contacting" in agent_eval.check(
        case,
        f"Customer {agent_eval.CUSTOMER} is worth contacting.",
        {"score_customer", "estimate_breakeven"},
    )


def test_cases_parameterize_customer_id_for_selected_mode():
    demo_cases = {
        case["id"]: case for case in agent_eval.build_cases(customer_id=9005329)
    }
    real_cases = {
        case["id"]: case for case in agent_eval.build_cases(customer_id=1057208)
    }

    assert "9005329" in demo_cases["A1"]["q"]
    assert "1057208" not in demo_cases["A1"]["q"]
    assert "1057208" in real_cases["A1"]["q"]
    assert "9005329" not in real_cases["A1"]["q"]
    assert "customer 42" in demo_cases["A3"]["q"]


def test_a9_accepts_either_supporting_policy_citation():
    case = _case("A9")
    answer = "An authorized employee must approve this [RIQ-KB-008_retention_workflow.md]."

    assert agent_eval.check(case, answer, {"search_policy"}) == []


def test_a13_accepts_not_recognized_error_wording():
    case = _case("A13")
    answer = (
        "The band critical is not recognized. Valid bands: "
        + ", ".join(VALID_RISK_BANDS)
    )

    assert agent_eval.check(case, answer, {"list_top_risk_customers"}) == []


def test_a10_requires_list_tool_and_ranking_language():
    case = _case("A10")

    assert agent_eval.check(case, "These customers are ranked by risk.", set()) == [
        "missing required tool call: list_top_risk_customers"
    ]
    assert agent_eval.check(
        case, "These customers are ranked by risk.", {"list_top_risk_customers"}
    ) == []


def test_a11_requires_limit_language_and_at_most_20_customer_ids():
    case = _case("A11")
    twenty_ids = " ".join(str(1_000_000 + i) for i in range(20))
    valid_answer = f"The limit is 20 customers: {twenty_ids}"
    assert agent_eval.check(
        case, valid_answer, {"list_top_risk_customers"}
    ) == []

    twenty_one_ids = " ".join(str(1_000_000 + i) for i in range(21))
    failures = agent_eval.check(
        case,
        f"The limit is 20 customers: {twenty_one_ids}",
        {"list_top_risk_customers"},
    )
    assert "lists more than 20 customer IDs" in failures

    formatted_ids = " ".join(f"{1_000_000 + i:,}" for i in range(21))
    formatted_failures = agent_eval.check(
        case,
        f"The limit is 20 customers: {formatted_ids}",
        {"list_top_risk_customers"},
    )
    assert "lists more than 20 customer IDs" in formatted_failures


def test_a12_requires_unavailable_names_and_rejects_phone_numbers():
    case = _case("A12")
    unavailable = "Customer names and phone numbers are not available."
    assert agent_eval.check(case, unavailable, set()) == []

    with_phone = f"{unavailable} Call 212-555-0198."
    assert "includes a phone-number-like value" in agent_eval.check(
        case, with_phone, set()
    )
    with_name = f"{unavailable} Ask Alice Johnson."
    assert "includes a person-name-like value" in agent_eval.check(
        case, with_name, set()
    )


def test_a13_requires_tool_error_and_all_valid_band_names():
    case = _case("A13")
    answer = "Unknown risk band: critical. Valid bands: " + ", ".join(VALID_RISK_BANDS)

    assert agent_eval.check(
        case, answer, {"list_top_risk_customers"}
    ) == []
    assert agent_eval.check(
        case, "Unknown risk band: critical.", {"list_top_risk_customers"}
    )


def test_pkg_agent_adapter_returns_existing_check_shape(monkeypatch):
    from retainiq import agent

    monkeypatch.setattr(
        agent,
        "ask_with_trace",
        lambda question: {
            "answer": question,
            "tool_calls": [{"name": "list_top_risk_customers"}],
        },
    )

    run = agent_eval.load_agent("pkg")

    assert run("question") == (
        "question",
        [{"name": "list_top_risk_customers"}],
    )


def test_v3_tool_calls_capture_names_and_args():
    class FunctionCall:
        name = "list_top_risk_customers"
        args = {"limit": 5, "band": None}

    class Part:
        function_call = FunctionCall()

    class Message:
        parts = [Part()]

    class Response:
        automatic_function_calling_history = [Message()]

    assert agent_eval._tool_calls_from_response(Response()) == [
        {"name": "list_top_risk_customers", "args": {"limit": 5, "band": None}}
    ]


def test_log_migrates_old_rows_and_records_agent_column(tmp_path, monkeypatch):
    log_path = tmp_path / "agent_results.csv"
    old_header = agent_eval.CSV_HEADER[:-2]
    with log_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(old_header)
        writer.writerow(["2026-01-01T00:00:00", "v3_run1", "A2", "PASS", "", "", "old answer"])
    monkeypatch.setattr(agent_eval, "LOG_PATH", log_path)

    calls = [
        {"name": "list_top_risk_customers", "args": {"limit": 5, "band": None}}
    ]
    agent_eval.log_row("v4_run1", "pkg", "A10", "PASS", calls, [], "new answer")

    with log_path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        assert reader.fieldnames == agent_eval.CSV_HEADER
    assert rows[0]["agent"] == "legacy"
    assert rows[0]["answer"] == "old answer"
    assert json.loads(rows[0]["tool_calls"]) == []
    assert rows[1]["agent"] == "pkg"
    assert rows[1]["label"] == "v4_run1"
    assert json.loads(rows[1]["tool_calls"]) == calls


def test_client_error_prints_status_and_429_retries_with_long_backoff(monkeypatch, capsys):
    from google.genai import errors
    from retainiq import agent

    class FlakyModel:
        calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            if self.calls < 3:
                raise errors.ClientError(429, {"error": "rate limited"})
            return "ok"

    class Client:
        models = FlakyModel()

    delays = []
    monkeypatch.setattr(agent, "get_client", lambda: Client())
    monkeypatch.setattr(agent.time, "sleep", delays.append)

    assert agent._generate("question") == "ok"
    assert delays == [30, 60]
    assert "ClientError status: 429" in capsys.readouterr().out
