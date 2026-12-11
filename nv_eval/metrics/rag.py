"""RAG evaluation metric builders."""

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)

from nv_eval.metrics.registry import register_metric


@register_metric("answer_relevancy")
def _answer_relevancy(judge, threshold):
    return AnswerRelevancyMetric(threshold=threshold, model=judge, async_mode=False)


@register_metric("contextual_precision")
def _contextual_precision(judge, threshold):
    return ContextualPrecisionMetric(threshold=threshold, model=judge, async_mode=False)


@register_metric("contextual_recall")
def _contextual_recall(judge, threshold):
    return ContextualRecallMetric(threshold=threshold, model=judge, async_mode=False)


@register_metric("faithfulness")
def _faithfulness(judge, threshold):
    return FaithfulnessMetric(threshold=threshold, model=judge, async_mode=False)
