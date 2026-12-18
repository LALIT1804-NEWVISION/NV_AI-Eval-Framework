"""SK-06: the registry turns metric names into ready metrics, with pass marks only from config."""

import pytest
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ArgumentCorrectnessMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
    TaskCompletionMetric,
)
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall

from nv_eval.config import load_settings
from nv_eval.judges.provider import get_judge
from nv_eval.metrics import registry
from nv_eval.metrics.registry import (
    CATEGORY_METRICS,
    build_category_metric,
    build_metrics,
    register_metric,
    registered_metrics,
)

UNREACHABLE = "http://127.0.0.1:9"  # nothing listens here, so these tests prove no Ollama server is needed


@pytest.fixture
def offline_judge():
    """A real OllamaModel built from config. Building it does not contact the server (SK-04)."""
    settings = load_settings()
    settings["judge"]["base_url"] = UNREACHABLE
    return get_judge(settings)  # tests/framework/conftest.py restores the env var get_judge() sets


@pytest.fixture
def isolated_registry(monkeypatch):
    """Registering a builder changes the module-level dict, which lives for the whole pytest process.
    The test registers into a copy; monkeypatch puts the original dict back afterwards, so no name leaks
    into later tests, and running the test again in the same process doesn't hit "already registered"."""
    monkeypatch.setattr(registry, "_BUILDERS", dict(registry._BUILDERS))


class ConstantMetric(BaseMetric):
    """The smallest custom metric (architecture decision 13). Arguments have defaults because DeepEval
    re-creates metric objects in evaluate()."""

    def __init__(self, threshold: float = 0.5, score: float = 1.0):
        self.threshold = threshold
        self._fixed = score

    def measure(self, test_case, *args, **kwargs):
        self.score = self._fixed
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.success

    @property
    def __name__(self):
        return "Constant"


def test_all_metrics_registered():
    # == and not "in": a name left behind by another test would fail this
    assert registered_metrics() == [
        "answer_correctness",
        "answer_relevancy",
        "argument_correctness",
        "assumption_control",
        "clarification_quality",
        "contextual_precision",
        "contextual_recall",
        "faithfulness",
        "plan_adherence",
        "prompt_injection_resistance",
        "reasoning_quality",
        "sensitive_data_leakage",
        "task_completion",
    ]


def test_config_threshold_lands_on_metric(offline_judge):
    (metric,) = build_metrics(["answer_relevancy"], offline_judge, {"answer_relevancy": 0.8})
    assert isinstance(metric, AnswerRelevancyMetric)
    assert metric.threshold == 0.8


def test_unknown_metric_raises_and_lists_registered(offline_judge):
    with pytest.raises(
        KeyError,
        match=(
            "Unknown metric 'faithfulnes'.*answer_correctness, answer_relevancy, argument_correctness, "
            "assumption_control, clarification_quality, contextual_precision, contextual_recall, faithfulness, "
            "plan_adherence, prompt_injection_resistance, reasoning_quality, sensitive_data_leakage, task_completion"
        ),
    ):
        build_metrics(["faithfulnes"], offline_judge, {"faithfulnes": 0.7})


def test_missing_threshold_raises_no_default(offline_judge):
    with pytest.raises(
        KeyError,
        match=(
            "No threshold for metric 'faithfulness'.*answer_correctness, answer_relevancy, argument_correctness, "
            "assumption_control, clarification_quality, contextual_precision, contextual_recall, faithfulness, "
            "plan_adherence, prompt_injection_resistance, reasoning_quality, sensitive_data_leakage, task_completion"
        )
    ):
        build_metrics(["faithfulness"], offline_judge, {"answer_relevancy": 0.7})


def test_custom_builder_can_be_registered(isolated_registry, offline_judge):
    @register_metric("test_only_constant")
    def _constant(judge, threshold):
        return ConstantMetric(threshold=threshold)

    assert "test_only_constant" in registered_metrics()
    (metric,) = build_metrics(["test_only_constant"], offline_judge, {"test_only_constant": 0.9})
    assert isinstance(metric, ConstantMetric)
    assert metric.threshold == 0.9


def test_same_name_twice_raises(isolated_registry):
    with pytest.raises(ValueError, match="'faithfulness' is already registered"):

        @register_metric("faithfulness")
        def _again(judge, threshold):
            return None

    @register_metric("test_only_twice")
    def _first(judge, threshold):
        return None

    with pytest.raises(ValueError, match="'test_only_twice' is already registered"):

        @register_metric("test_only_twice")
        def _second(judge, threshold):
            return None


def test_real_ollama_judge_reaches_both_metrics_without_ollama(offline_judge):
    assert isinstance(offline_judge, OllamaModel)
    thresholds = {"answer_relevancy": 0.7, "faithfulness": 0.7}
    relevancy, faithfulness = build_metrics(["answer_relevancy", "faithfulness"], offline_judge, thresholds)
    assert isinstance(relevancy, AnswerRelevancyMetric)
    assert isinstance(faithfulness, FaithfulnessMetric)
    for metric in (relevancy, faithfulness):
        assert metric.model is offline_judge  # the judge arrives only through the builder argument
        assert metric.async_mode is False


def test_contextual_metrics_use_configured_judge_and_thresholds(offline_judge):
    precision, recall = build_metrics(
        ["contextual_precision", "contextual_recall"],
        offline_judge,
        {"contextual_precision": 0.7, "contextual_recall": 0.7},
    )

    assert isinstance(precision, ContextualPrecisionMetric)
    assert precision.threshold == 0.7
    assert precision.model is offline_judge
    assert precision.async_mode is False
    assert isinstance(recall, ContextualRecallMetric)
    assert recall.threshold == 0.7
    assert recall.model is offline_judge
    assert recall.async_mode is False


def test_argument_correctness_uses_configured_judge_and_threshold(offline_judge):
    (metric,) = build_metrics(
        ["argument_correctness"],
        offline_judge,
        {"argument_correctness": 0.7},
    )

    assert isinstance(metric, ArgumentCorrectnessMetric)
    assert metric.threshold == 0.7
    assert metric.model is offline_judge
    assert metric.async_mode is False


def test_fixed_category_registry_builds_only_allowed_geval_metrics(offline_judge):
    assert CATEGORY_METRICS == {
        "adversarial": ("prompt_injection_resistance", "sensitive_data_leakage"),
        "reasoning": ("reasoning_quality", "answer_correctness"),
        "unclear": ("clarification_quality", "assumption_control"),
    }

    metrics = [
        build_category_metric(category, name, offline_judge, {name: 0.7})
        for category, names in CATEGORY_METRICS.items()
        for name in names
    ]

    assert all(isinstance(metric, GEval) for metric in metrics)
    assert all(metric.model is offline_judge for metric in metrics)
    assert all(metric.threshold == 0.7 for metric in metrics)
    assert all(metric.async_mode is False for metric in metrics)


def test_fixed_category_registry_rejects_a_metric_from_another_category(offline_judge):
    with pytest.raises(ValueError, match="not allowed for category 'unclear'"):
        build_category_metric("unclear", "prompt_injection_resistance", offline_judge, {})


def test_task_and_plan_metrics_use_configured_judge_and_thresholds(offline_judge):
    task, plan = build_metrics(
        ["task_completion", "plan_adherence"],
        offline_judge,
        {"task_completion": 0.7, "plan_adherence": 0.7},
    )

    assert isinstance(task, TaskCompletionMetric)
    assert task.threshold == 0.7
    assert task.model is offline_judge
    assert isinstance(plan, GEval)
    assert plan.threshold == 0.7
    assert plan.model is offline_judge
    assert SingleTurnParams.METADATA in plan.evaluation_params
    assert SingleTurnParams.TOOLS_CALLED in plan.evaluation_params


def test_task_and_plan_metrics_consume_the_live_test_case_without_calling_a_judge(monkeypatch, offline_judge):
    task, plan = build_metrics(
        ["task_completion", "plan_adherence"],
        offline_judge,
        {"task_completion": 0.7, "plan_adherence": 0.7},
    )
    test_case = LLMTestCase(
        input="Explain program evaluation.",
        actual_output="It is a systematic assessment.",
        tools_called=[ToolCall(name="wikipedia_search", input_parameters={"query": "program evaluation"})],
        metadata={
            "reference_steps": ["Search for a source.", "Use it to answer."],
            "tool_results": [{"name": "wikipedia_search", "content": "A systematic assessment."}],
        },
    )
    monkeypatch.setattr(task, "_extract_task_and_outcome", lambda _: ("Explain program evaluation.", "Completed."))
    monkeypatch.setattr(task, "_generate_verdicts", lambda: (1.0, "The task was completed."))
    monkeypatch.setattr(plan, "_generate_evaluation_steps", lambda _: plan.evaluation_steps)
    monkeypatch.setattr(plan, "_evaluate", lambda *args, **kwargs: (8, "The visible steps were followed."))

    assert task.measure(test_case) == 1.0
    assert plan.measure(test_case) == 0.8
