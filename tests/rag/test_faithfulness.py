import pytest

from nv_eval.metrics.registry import build_metrics
from nv_eval.runner import gate


@pytest.mark.llm
@pytest.mark.dataset("datasets/rag/faithfulness.json")
def test_faithfulness(golden, response, judge, settings):
    metrics = build_metrics(golden.additional_metadata["metrics"], judge, settings["thresholds"])
    gate.check(golden, response, metrics)
