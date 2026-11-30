"""Run metadata (SK-08), plus shared fixtures and golden parametrization (SK-09). Tests stay a few lines long."""

import pytest

from nv_eval.adapters import get_adapter
from nv_eval.config import ROOT, load_settings
from nv_eval.data.loader import load_goldens, select
from nv_eval.judges.provider import describe_judge, get_judge
from nv_eval.metrics.registry import registered_metrics
from nv_eval.reporting.allure import write_run_metadata

_SELECTED = pytest.StashKey[int]()  # goldens kept by the filters, across the whole run


def pytest_addoption(parser):
    group = parser.getgroup("nv-eval", "goldens selection")
    group.addoption("--priority", choices=["high", "medium", "low"], help="run only goldens with this priority")
    group.addoption("--category", help="run only goldens in this category")
    group.addoption("--tag", action="append", help="run goldens carrying this tag (repeatable)")


def pytest_configure(config):
    config.addinivalue_line("markers", "dataset(path): goldens file this test runs over (one test per golden)")


def pytest_generate_tests(metafunc):
    """A test marked @pytest.mark.dataset("datasets/rag/basic.json") that asks for `golden`
    becomes one test per golden, filtered by --priority / --category / --tag."""
    marker = metafunc.definition.get_closest_marker("dataset")
    if marker is None or "golden" not in metafunc.fixturenames:
        return
    goldens = load_goldens(ROOT / marker.args[0], metric_names=set(registered_metrics()))
    opt = metafunc.config.getoption
    goldens = select(goldens, priority=opt("priority"), category=opt("category"), tags=opt("tag"))
    metafunc.config.stash[_SELECTED] = metafunc.config.stash.get(_SELECTED, 0) + len(goldens)
    metafunc.parametrize("golden", goldens, ids=[g.name for g in goldens])


def pytest_collection_modifyitems(session, config, items):
    """A filter that matches no golden in the whole run is a mistake, not a green run."""
    filters = [f"--{name}" for name in ("priority", "category", "tag") if config.getoption(name)]
    if filters and _SELECTED in config.stash and config.stash[_SELECTED] == 0:
        raise pytest.UsageError(f"No goldens match {' '.join(filters)}. Check the spelling against the datasets.")


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def adapter(settings):
    return get_adapter(settings)


@pytest.fixture(scope="session")
def judge(settings):
    return get_judge(settings)


def pytest_sessionfinish(session, exitstatus):
    """Stamp every run with what produced it. Hooks can't use fixtures, so settings are loaded directly."""
    results_dir = session.config.getoption("--alluredir", default=None)
    if results_dir:
        settings = load_settings()
        write_run_metadata(results_dir, adapter=settings["adapter"]["name"], judge=describe_judge(settings))
