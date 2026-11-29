"""SK-04: the judge is built from config; timeout and attempts reach DeepEval."""

import os

import pytest

from nv_eval.config import load_settings
from nv_eval.judges.provider import describe_judge, get_judge


def test_judge_from_config_sets_timeout_and_attempts():
    # tests/framework/conftest.py restores DEEPEVAL_RETRY_MAX_ATTEMPTS after each test, so the 3 doesn't leak
    s = load_settings()
    s["judge"].update(timeout_seconds=30, max_attempts=3)
    judge = get_judge(s)  # building OllamaModel does not contact the server
    assert judge.kwargs.get("timeout") == 30
    assert os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] == "3"
    assert describe_judge(s) == f"ollama:{s['judge']['model']}"


def test_unknown_judge_provider():
    s = load_settings()
    s["judge"]["provider"] = "nope"
    with pytest.raises(ValueError):
        get_judge(s)
