import pytest

from nv_eval.adapters.aut_api import AUTResponseError, AUTTestDataAdapter
from nv_eval.adapters.base import AppResponse


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


class FakeSession:
    def __init__(self, body):
        self.body = body
        self.headers = {}
        self.request = None

    def post(self, url, *, json, timeout):
        self.request = (url, json, timeout)
        return FakeResponse(self.body)


def test_adapter_maps_aut_response_and_sends_case_id():
    session = FakeSession(
        {
            "answer": "The answer.",
            "session_id": "session-123",
            "retrieved_context": [{"id": "chunk-123", "page_content": "A source."}],
            "tool_calls": [{"id": "call-123", "name": "search", "args": {"query": "topic"}}],
            "tool_results": [{"content": "A source."}],
        }
    )
    adapter = AUTTestDataAdapter(
        base_url="http://localhost:8000/",
        session=session,
    )

    response = adapter.ask("Question?", test_case_id="RAG-001")

    assert isinstance(response, AppResponse)
    url, payload, timeout = session.request
    assert url == "http://localhost:8000/api/v1/chat"
    assert payload["question"] == "Question?"
    assert payload["session_id"].startswith("rag-eval-RAG-001-")
    assert timeout == 180
    assert response.actual_output == "The answer."
    assert response.question == "Question?"
    assert response.session_id == "session-123"
    assert response.retrieval_context == ["A source."]
    assert response.retrieval_context_raw == [{"id": "chunk-123", "page_content": "A source."}]
    assert response.raw["retrieved_context"] == [{"id": "chunk-123", "page_content": "A source."}]
    assert response.tool_calls_raw == [{"id": "call-123", "name": "search", "args": {"query": "topic"}}]
    assert [(call.name, call.input_parameters) for call in response.tools_called] == [
        ("search", {"query": "topic"})
    ]
    assert response.tool_results == [{"content": "A source."}]
    assert response.raw == session.body


def test_adapter_reports_missing_answer():
    adapter = AUTTestDataAdapter(
        base_url="http://localhost:8000",
        session=FakeSession({"retrieved_context": ["source"]}),
    )

    with pytest.raises(AUTResponseError, match="no non-empty answer"):
        adapter.ask("Question?", test_case_id="RAG-002")
