"""The skeleton's end-to-end test: every RAG golden goes to the app through the adapter; the gate decides."""

import pytest

from nv_eval.metrics.registry import build_metrics
from nv_eval.runner import gate


@pytest.mark.llm
@pytest.mark.dataset("datasets/rag/basic.json")
def test_rag(golden, adapter, judge, settings):
    response = adapter.ask(golden.input)
    metrics = build_metrics(golden.additional_metadata["metrics"], judge, settings["thresholds"])
    gate.check(golden, response, metrics)
