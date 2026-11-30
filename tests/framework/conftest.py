"""Shared by the offline framework tests (created by SK-04)."""

import os

import pytest


@pytest.fixture(autouse=True)
def restore_judge_retry_env(monkeypatch):
    """get_judge() writes DEEPEVAL_RETRY_MAX_ATTEMPTS into os.environ. setenv records the value from before the
    test, even "not set", and pytest puts it back afterwards, so nothing leaks into later tests.
    delenv(..., raising=False) would record nothing when the variable is unset, and the value would leak."""
    monkeypatch.setenv("DEEPEVAL_RETRY_MAX_ATTEMPTS", os.environ.get("DEEPEVAL_RETRY_MAX_ATTEMPTS", "2"))
