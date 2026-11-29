"""RAG evaluation metric builders.

Module docstring line above from Lalit Gupta's 13 Nov scaffold. SK-06: registered when nv_eval.metrics is imported.
FaithfulnessMetric needs retrieval_context, which the RAG adapter (SK-03) fills with the app's real chunks.
"""

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric

from nv_eval.metrics.registry import register_metric


@register_metric("answer_relevancy")
def _answer_relevancy(judge, threshold):
    return AnswerRelevancyMetric(threshold=threshold, model=judge, async_mode=False)


@register_metric("faithfulness")
def _faithfulness(judge, threshold):
    return FaithfulnessMetric(threshold=threshold, model=judge, async_mode=False)
