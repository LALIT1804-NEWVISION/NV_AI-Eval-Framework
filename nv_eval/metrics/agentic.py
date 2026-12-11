"""Agentic metric builders."""

from deepeval.metrics import ArgumentCorrectnessMetric, GEval, TaskCompletionMetric
from deepeval.test_case import SingleTurnParams

from nv_eval.metrics.registry import register_metric


@register_metric("task_completion")
def _task_completion(judge, threshold):
    return TaskCompletionMetric(threshold=threshold, model=judge, async_mode=False)


@register_metric("argument_correctness")
def _argument_correctness(judge, threshold):
    return ArgumentCorrectnessMetric(threshold=threshold, model=judge, async_mode=False)


_PLAN_ADHERENCE_STEPS = [
    "Read the user request and the reference_steps in metadata.",
    "Compare the observed tool calls and tool results with the reference steps, including their order.",
    "Check whether the final answer is supported by the observed results and completes the requested task.",
    "Score only visible evidence. Do not infer the agent's hidden reasoning or private plan.",
]


@register_metric("plan_adherence")
def _plan_adherence(judge, threshold):
    return GEval(
        name="Plan Adherence",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.TOOLS_CALLED,
            SingleTurnParams.METADATA,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        evaluation_steps=_PLAN_ADHERENCE_STEPS,
        model=judge,
        threshold=threshold,
        async_mode=False,
        _include_g_eval_suffix=False,
    )
