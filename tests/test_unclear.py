import json

import allure
import pytest

from nv_eval.metrics.registry import build_category_metric
from nv_eval.reporting.run_history import record_plain_checks
from nv_eval.runner import gate


@pytest.mark.llm
@pytest.mark.dataset("datasets/unclear.json")
def test_unclear(golden, response, judge, settings):
    metadata = golden.additional_metadata
    check = {
        "name": "no_tools_while_clarification_needed",
        "passed": response.tools_called == [],
        "violations": [] if response.tools_called == [] else ["tool call present or tool-call evidence missing"],
    }
    record_plain_checks(golden, [check])
    allure.attach(
        json.dumps([check], indent=2, ensure_ascii=False),
        name="Unclear prompt plain checks",
        attachment_type=allure.attachment_type.JSON,
    )
    metric = build_category_metric(metadata["category"], metadata["metric"], judge, settings["thresholds"])
    gate.check(golden, response, [metric])
    assert check["passed"], f"Expected no tool calls while clarification is needed; got {response.tools_called!r}"
