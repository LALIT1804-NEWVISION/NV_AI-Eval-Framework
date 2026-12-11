"""SK-01: settings load from config, and env/local override works"""

import os

from nv_eval.config import load_settings
from nv_eval.judges.provider import get_judge


def test_settings_load_and_env_override(monkeypatch):
    monkeypatch.setenv("NV_EVAL_ADAPTER", "stub")
    s = load_settings()
    assert s["adapter"]["name"] == "stub"
    assert "answer_relevancy" in s["thresholds"]
    assert s["thresholds"]["argument_correctness"] == 0.7
    assert s["thresholds"]["contextual_precision"] == 0.7
    assert s["thresholds"]["contextual_recall"] == 0.7


def test_judge_sets_deepeval_per_attempt_timeout(monkeypatch):
    settings = load_settings()
    settings["judge"]["deepeval_per_attempt_timeout_seconds"] = 300

    get_judge(settings)

    assert os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] == "300"
