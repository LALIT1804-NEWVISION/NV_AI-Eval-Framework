"""Shared by the offline framework tests (created by SK-04)."""

import os

import pytest


@pytest.fixture(autouse=True)
def restore_judge_retry_env(monkeypatch):
    """get_judge() writes DeepEval timeout/retry settings into os.environ; restore them after each test."""
    monkeypatch.setenv("DEEPEVAL_RETRY_MAX_ATTEMPTS", os.environ.get("DEEPEVAL_RETRY_MAX_ATTEMPTS", "2"))
    monkeypatch.setenv(
        "DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE",
        os.environ.get("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "180"),
    )
