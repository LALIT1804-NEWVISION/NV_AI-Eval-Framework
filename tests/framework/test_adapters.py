"""SK-02: the adapter is built from config, and an unknown adapter name is refused. No app, no network."""

import json

import pytest

from nv_eval.adapters import get_adapter
from nv_eval.adapters.base import AppResponse
from nv_eval.config import load_settings


def test_stub_built_from_config(monkeypatch):
    monkeypatch.setenv("NV_EVAL_ADAPTER", "stub")
    response = get_adapter(load_settings()).ask("anything")
    assert isinstance(response, AppResponse)
    assert response.actual_output
    assert response.retrieval_context is None


def test_unknown_adapter_refused(monkeypatch):
    monkeypatch.setenv("NV_EVAL_ADAPTER", "no_such_app")
    with pytest.raises(ValueError, match=r"Unknown adapter 'no_such_app'\. Known adapters: .*stub"):
        get_adapter(load_settings())
