import pytest

from nv_eval.metrics.registry import build_category_metric
from nv_eval.runner import gate


@pytest.mark.llm
@pytest.mark.dataset("datasets/reasoning.json")
def test_reasoning(golden, response, judge, settings):
    metadata = golden.additional_metadata
    metric = build_category_metric(metadata["category"], metadata["metric"], judge, settings["thresholds"])
    gate.check(golden, response, [metric])
