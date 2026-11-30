"""Evaluation gate test entry point.

Proves the gate fails when it should and reports errors separately. No LLM: runs in CI on every PR.
Every test answers "banana banana banana" (the old repo's probe, where 37 tests passed at score 0).
Module docstring's first line: Lalit Gupta's scaffold.
"""

import pytest
from deepeval.dataset import Golden
from deepeval.metrics.base_metric import BaseMetric

from nv_eval.adapters.stub import StubAdapter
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
