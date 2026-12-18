"""Shared fixtures for loading static cases and enriching them with AUT responses."""

import pytest
from deepeval.dataset import Golden

from nv_eval.adapters import get_adapter
from nv_eval.adapters.base import AppResponse
from nv_eval.config import ROOT, load_settings
from nv_eval.data.loader import load_goldens, select
from nv_eval.judges.provider import describe_judge, get_judge
from nv_eval.metrics.registry import registered_metrics, validate_category_metric
from nv_eval.reporting.allure import write_run_metadata
from nv_eval.reporting.run_history import reset_run_history, write_run_history

_SELECTED = pytest.StashKey[int]()


def pytest_addoption(parser):
    group = parser.getgroup("nv-eval", "goldens selection")
    group.addoption("--priority", choices=["high", "medium", "low"], help="run only goldens with this priority")
    group.addoption("--category", help="run goldens in this category")
    group.addoption("--tag", action="append", help="run goldens carrying this tag (repeatable)")


def pytest_configure(config):
    config.addinivalue_line("markers", "dataset(path): test-data file evaluated one case at a time")


def pytest_generate_tests(metafunc):
    marker = metafunc.definition.get_closest_marker("dataset")
    if marker is None or "test_data" not in metafunc.fixturenames:
        return

    goldens = load_goldens(
        ROOT / marker.args[0],
        metric_names=set(registered_metrics()),
        allow_missing_runtime_fields=True,
    )
    for golden in goldens:
        metadata = golden.additional_metadata or {}
        metric = metadata.get("metric")
        if metric is not None:
            validate_category_metric(metadata.get("category"), metric)
    get_option = metafunc.config.getoption
    goldens = select(
        goldens,
        priority=get_option("priority"),
        category=get_option("category"),
        tags=get_option("tag"),
    )
    metafunc.config.stash[_SELECTED] = metafunc.config.stash.get(_SELECTED, 0) + len(goldens)
    metafunc.parametrize("test_data", goldens, ids=[golden.name for golden in goldens])


def pytest_collection_modifyitems(session, config, items):
    filters = [f"--{name}" for name in ("priority", "category", "tag") if config.getoption(name)]
    if filters and _SELECTED in config.stash and config.stash[_SELECTED] == 0:
        raise pytest.UsageError(f"No goldens match {' '.join(filters)}. Check the spelling against the datasets.")


def pytest_sessionstart(session):
    reset_run_history()


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def adapter(settings):
    return get_adapter(settings)


@pytest.fixture(scope="session")
def judge(settings):
    return get_judge(settings)


@pytest.fixture
def evaluated_case(test_data: Golden, adapter) -> tuple[Golden, AppResponse]:
    response = adapter.ask(test_data.input, test_case_id=test_data.name)
    metrics = set((test_data.additional_metadata or {}).get("metrics") or [])
    context_metrics = metrics.intersection({"faithfulness", "contextual_precision", "contextual_recall"})
    if context_metrics:
        if response.retrieval_context is None:
            raise ValueError(
                f"{test_data.name}: the AUT response has no retrieval context required by "
                f"{', '.join(sorted(context_metrics))}"
            )
    tool_metrics = metrics.intersection({"argument_correctness", "plan_adherence"})
    if tool_metrics and response.tools_called is None:
        required_by = ", ".join(sorted(tool_metrics))
        raise ValueError(f"{test_data.name}: the AUT adapter did not return tool calls required by {required_by}")
    if "argument_correctness" in metrics and not response.tools_called:
        raise ValueError(f"{test_data.name}: Argument Correctness requires at least one AUT tool call")
    if "plan_adherence" in metrics and response.tool_results is None:
        raise ValueError(f"{test_data.name}: the AUT response has no tool results required by plan_adherence")

    metadata = dict(test_data.additional_metadata or {})
    metadata.update(
        {
            "session_id": response.session_id,
            "question": response.question,
            "tool_calls": (
                [call.model_dump(mode="json") for call in response.tools_called]
                if response.tools_called is not None
                else None
            ),
            "tool_results": response.tool_results,
        }
    )
    golden = Golden(
        name=test_data.name,
        input=test_data.input,
        actual_output=response.actual_output,
        expected_output=test_data.expected_output,
        retrieval_context=response.retrieval_context,
        context=test_data.context,
        additional_metadata=metadata,
    )
    return golden, response


@pytest.fixture
def golden(evaluated_case):
    return evaluated_case[0]


@pytest.fixture
def response(evaluated_case):
    return evaluated_case[1]


def pytest_sessionfinish(session, exitstatus):
    write_run_history()
    results_dir = session.config.getoption("--alluredir", default=None)
    if results_dir:
        settings = load_settings()
        write_run_metadata(
            results_dir,
            adapter=settings["adapter"]["name"],
            judge=describe_judge(settings),
        )
