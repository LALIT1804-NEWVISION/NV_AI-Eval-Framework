"""Run metadata for the Allure report. SK-09 adds fixtures and the golden filters to this file."""

from nv_eval.config import load_settings
from nv_eval.judges.provider import describe_judge
from nv_eval.reporting.allure import write_run_metadata


def pytest_sessionfinish(session, exitstatus):
    """Stamp every run with what produced it. Hooks can't use fixtures, so settings are loaded directly."""
    results_dir = session.config.getoption("--alluredir", default=None)
    if results_dir:
        settings = load_settings()
        write_run_metadata(results_dir, adapter=settings["adapter"]["name"], judge=describe_judge(settings))
