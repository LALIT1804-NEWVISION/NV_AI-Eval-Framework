"""Evaluation gate test entry point.

Proves the gate fails when it should and reports errors separately. No LLM: runs in CI on every PR.
Every test answers "banana banana banana" (the old repo's probe, where 37 tests passed at score 0).
Module docstring's first line: Lalit Gupta's scaffold.
"""

import json

import pytest
from deepeval.dataset import Golden
from deepeval.metrics import GEval, TaskCompletionMetric
from deepeval.metrics.base_metric import BaseMetric
from deepeval.test_case import ToolCall

from nv_eval.adapters.base import AppResponse
from nv_eval.adapters.stub import StubAdapter
from nv_eval.metrics.registry import build_metrics
from nv_eval.runner import gate


class FixedScoreMetric(BaseMetric):
    """A metric that always returns the score you give it (or raises, to imitate a judge that couldn't answer)."""

    def __init__(
        self,
        fixed_score: float = 0.0,
        threshold: float = 0.5,
        raise_error: Exception | None = None,
        name: str = "FixedScore",
    ):
        # Every __init__ argument needs a default: DeepEval's copy_metrics() re-creates metrics (evaluate() does, and
        # so do async runs) as type(metric)(**args), passing only the arguments it finds as attributes of the same
        # name; anything it can't find must have a default, or the copy raises TypeError. The score argument is named
        # fixed_score, like the attribute, so a copy keeps it: named score, it would pick up the gate's reset None.
        self.fixed_score = fixed_score
        self.threshold = threshold
        self.raise_error = raise_error
        self.name = name
        self.async_mode = False
        self.strict_mode = False
        self.include_reason = True
        self.evaluation_model = "none"

    def measure(self, test_case, *args, **kwargs) -> float:
        if self.raise_error:
            raise self.raise_error
        self.score = self.fixed_score
        self.success = self.score >= self.threshold
        self.reason = f"fixed score {self.score}"
        return self.score

    async def a_measure(self, test_case, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return self.name


QUESTION = "What colors does the iPhone 16 come in?"
BANANA = StubAdapter(answer="banana banana banana").ask(QUESTION)


def golden(number: int) -> Golden:
    """One golden id per test (GATE-001, GATE-002, ...), so each test has its own title in the Allure report."""
    return Golden(name=f"GATE-{number:03d}", input=QUESTION, expected_output="Black, White")


@pytest.fixture
def attached(monkeypatch):
    """Records every metric table check() attaches, and still attaches it to the Allure report."""
    tables = []
    real_attach = gate.report.attach_metric_table

    def record(rows):
        tables.append(rows)
        real_attach(rows)

    monkeypatch.setattr(gate.report, "attach_metric_table", record)
    return tables


def test_score_zero_fails(attached):
    with pytest.raises(AssertionError):
        gate.check(golden(1), BANANA, [FixedScoreMetric(fixed_score=0.0, threshold=0.5)])
    assert [row["status"] for row in attached[0]] == ["Fail"]


def test_score_equal_to_threshold_passes(attached):
    rows = gate.check(golden(2), BANANA, [FixedScoreMetric(fixed_score=0.5, threshold=0.5)])
    pass_row = {"metric": "FixedScore", "score": 0.5, "threshold": 0.5, "status": "Pass", "reason": "fixed score 0.5"}
    assert rows == [pass_row]
    assert attached == [rows]


def test_one_pass_one_fail_fails():
    with pytest.raises(AssertionError):
        gate.check(golden(3), BANANA, [FixedScoreMetric(fixed_score=0.9), FixedScoreMetric(fixed_score=0.1)])


def test_empty_metric_list_raises_value_error():
    with pytest.raises(ValueError, match="no metrics"):
        gate.check(golden(4), BANANA, [])


def test_build_test_case_passes_reference_steps_and_tool_results():
    case_golden = Golden(
        name="PLAN-001",
        input="Do a task",
        expected_output="The expected answer",
        additional_metadata={"reference_steps": ["Search", "Answer"]},
    )
    response = AppResponse(
        actual_output="The actual answer",
        tools_called=[],
        raw={"tool_results": [{"name": "search", "content": "result"}]},
    )

    test_case = gate.build_test_case(case_golden, response)

    assert test_case.metadata == {
        "reference_steps": ["Search", "Answer"],
        "tool_results": [{"name": "search", "content": "result"}],
    }


def test_allure_exchange_attaches_agent_tool_evidence(monkeypatch):
    attached = []

    def fake_attach(body, name, **kwargs):
        attached.append((name, body, kwargs.get("attachment_type")))

    monkeypatch.setattr(gate.report.allure.dynamic, "title", lambda *_: None)
    monkeypatch.setattr(gate.report.allure.dynamic, "tag", lambda *_: None)
    monkeypatch.setattr(gate.report.allure, "attach", fake_attach)
    actual_tool = ToolCall(name="wikipedia_search", input_parameters={"query": "program evaluation"})
    case_golden = Golden(
        name="AGENT-001",
        input="Explain program evaluation.",
        expected_output="A systematic evaluation.",
        additional_metadata={"reference_steps": ["Search", "Answer"]},
    )
    response = AppResponse(
        actual_output="A systematic evaluation.",
        retrieval_context=["Search result."],
        tools_called=[actual_tool],
        latency_ms=42.5,
        retrieval_context_raw=[{"id": "chunk-1", "page_content": "Search result."}],
        tool_calls_raw=[{"id": "call-1", "name": "wikipedia_search", "args": {"query": "program evaluation"}}],
        raw={
            "answer": "A systematic evaluation.",
            "session_id": "session-AGENT-001",
            "retrieved_context": [{"id": "chunk-1", "page_content": "Search result."}],
            "tool_calls": [{"id": "call-1", "name": "wikipedia_search", "args": {"query": "program evaluation"}}],
            "tool_results": [{"tool_call_id": "call-1", "content": "Search result."}],
            "plan": [
                {
                    "step": 1,
                    "content": "",
                    "tool_calls": [{"name": "wikipedia_search", "args": {"query": "program evaluation"}}],
                }
            ],
            "trace_id": "trace-AGENT-001",
            "span_id": "span-AGENT-001",
        },
        session_id="session-AGENT-001",
        question="Explain program evaluation.",
    )

    gate.report.attach_exchange(case_golden, response)

    names = {name for name, _, _ in attached}
    assert {
        "Input",
        "AUT question",
        "Session ID",
        "Actual output",
        "Expected output",
        "Actual tool calls",
        "Reference steps",
        "Actual tool results",
        "Retrieval context",
    } <= names
    assert "AUT latency (ms)" not in names
    tool_calls = json.loads(next(body for name, body, _ in attached if name == "Actual tool calls"))
    retrieval_context = json.loads(next(body for name, body, _ in attached if name == "Retrieval context"))
    assert tool_calls[0]["id"] == "call-1"
    assert retrieval_context[0]["id"] == "chunk-1"
    raw_response = json.loads(next(body for name, body, _ in attached if name == "AUT raw response"))
    assert raw_response["plan"][0]["tool_calls"][0]["name"] == "wikipedia_search"
    assert raw_response["tool_results"][0]["tool_call_id"] == "call-1"
    assert raw_response["retrieved_context"][0]["id"] == "chunk-1"
    assert raw_response["trace_id"] == "trace-AGENT-001"


def test_gate_runs_task_and_plan_metrics_without_agent_trace(monkeypatch, judge):
    task, plan = build_metrics(
        ["task_completion", "plan_adherence"],
        judge,
        {"task_completion": 0.7, "plan_adherence": 0.7},
    )

    def extract_task_and_outcome(metric, test_case):
        return test_case.input, f"Completed with threshold {metric.threshold}."

    def generate_verdicts(metric):
        return 1.0, f"Task completed at threshold {metric.threshold}."

    def generate_evaluation_steps(metric, multimodal):
        assert multimodal is False
        return metric.evaluation_steps

    def evaluate_plan(metric, test_case, **kwargs):
        assert kwargs["multimodal"] is False
        steps = test_case.metadata["reference_steps"]
        return 8, f"Reviewed {len(steps)} steps for {metric.__name__}."

    monkeypatch.setattr(TaskCompletionMetric, "_extract_task_and_outcome", extract_task_and_outcome)
    monkeypatch.setattr(TaskCompletionMetric, "_generate_verdicts", generate_verdicts)
    monkeypatch.setattr(GEval, "_generate_evaluation_steps", generate_evaluation_steps)
    monkeypatch.setattr(GEval, "_evaluate", evaluate_plan)
    case_golden = Golden(
        name="AGENT-METRIC-001",
        input="Explain program evaluation.",
        expected_output="A systematic assessment.",
        additional_metadata={"reference_steps": ["Search", "Answer"]},
    )
    response = AppResponse(
        actual_output="A systematic assessment.",
        tools_called=[ToolCall(name="wikipedia_search", input_parameters={"query": "program evaluation"})],
        raw={"tool_results": [{"name": "wikipedia_search", "content": "A systematic assessment."}]},
    )

    rows = gate.check(case_golden, response, [task, plan])

    assert [(row["metric"], row["score"], row["status"]) for row in rows] == [
        ("Task Completion", 1.0, "Pass"),
        ("Plan Adherence", 0.8, "Pass"),
    ]


def test_timeout_is_error_not_fail(attached):
    timeout = TimeoutError("judge did not answer within 120 s")
    with pytest.raises(TimeoutError) as raised:
        gate.check(golden(5), BANANA, [FixedScoreMetric(raise_error=timeout)])
    assert raised.value is timeout  # re-raised unchanged, not turned into an AssertionError
    assert attached[0][0]["status"] == "Error"
    assert attached[0][0]["reason"] == "TimeoutError: judge did not answer within 120 s"


def test_rows_show_pass_and_fail(attached):
    metrics = [
        FixedScoreMetric(fixed_score=0.9, threshold=0.5, name="High"),
        FixedScoreMetric(fixed_score=0.1, name="Low"),
    ]
    with pytest.raises(AssertionError):
        gate.check(golden(6), BANANA, metrics)
    assert [(row["metric"], row["score"], row["threshold"], row["status"]) for row in attached[0]] == [
        ("High", 0.9, 0.5, "Pass"),
        ("Low", 0.1, 0.5, "Fail"),
    ]
    assert attached[0][1]["reason"] == "fixed score 0.1"


def test_metrics_after_an_error_are_not_run(attached):
    refused = ConnectionError("judge refused the connection")
    metrics = [
        FixedScoreMetric(fixed_score=0.9, name="First"),
        FixedScoreMetric(raise_error=refused, name="Second"),
        FixedScoreMetric(fixed_score=0.9, name="Third"),
    ]
    with pytest.raises(ConnectionError):
        gate.check(golden(7), BANANA, metrics)
    assert [(row["metric"], row["status"]) for row in attached[0]] == [
        ("First", "Pass"),
        ("Second", "Error"),
        ("Third", "Error"),
    ]
    assert attached[0][1]["reason"] == "ConnectionError: judge refused the connection"
    assert attached[0][2]["reason"] == "not run: stopped after Second errored"


def test_reused_metric_does_not_keep_an_old_score(attached):
    metric = FixedScoreMetric(fixed_score=0.9)
    gate.check(golden(8), BANANA, [metric])  # first run: Pass with 0.9
    metric.raise_error = TimeoutError("judge did not answer within 120 s")
    with pytest.raises(TimeoutError):
        gate.check(golden(8), BANANA, [metric])  # same object, next run errors before scoring
    assert attached[1][0]["status"] == "Error"  # not the stale Pass left over from the first run
    assert attached[1][0]["score"] is None
