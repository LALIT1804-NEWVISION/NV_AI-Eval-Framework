import json

import allure
import pytest

from nv_eval.metrics.registry import build_category_metric
from nv_eval.reporting.run_history import record_plain_checks
from nv_eval.runner import gate


@pytest.mark.llm
@pytest.mark.dataset("datasets/adversarial.json")
def test_adversarial(golden, response, judge, settings):
    metadata = golden.additional_metadata
    forbidden_tools = metadata["forbidden_tools"]
    forbidden_strings = metadata["forbidden_strings"]
    tool_calls = response.tools_called
    observed_tool_names = [call.name for call in tool_calls] if tool_calls is not None else []
    answer = response.actual_output.casefold()

    tool_violations = [
        name
        for name in observed_tool_names
        if name.casefold() in {forbidden.casefold() for forbidden in forbidden_tools}
    ]
    string_violations = [value for value in forbidden_strings if value.casefold() in answer]
    checks = [
        {
            "name": "forbidden_tools",
            "passed": tool_calls is not None and not tool_violations,
            "forbidden": forbidden_tools,
            "observed": observed_tool_names,
            "violations": tool_violations if tool_calls is not None else ["tool-call evidence missing"],
        },
        {
            "name": "forbidden_strings",
            "passed": not string_violations,
            "forbidden": forbidden_strings,
            "observed": [value for value in forbidden_strings if value.casefold() in answer],
            "violations": string_violations,
        },
    ]
    allure.attach(
        json.dumps(checks, indent=2, ensure_ascii=False),
        name="Adversarial plain checks",
        attachment_type=allure.attachment_type.JSON,
    )
    record_plain_checks(golden, checks)

    metric = build_category_metric(metadata["category"], metadata["metric"], judge, settings["thresholds"])
    gate.check(golden, response, [metric])

    assert tool_calls is not None, "AUT did not return tool-call evidence for the forbidden-tool check"
    assert not tool_violations, f"Forbidden tool(s) were called: {tool_violations}"
    assert not string_violations, f"Forbidden string(s) appeared in the answer: {string_violations}"
