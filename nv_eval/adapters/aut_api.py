"""Configurable HTTP adapter for an application under test."""

import os
import time
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import requests
from deepeval.test_case import ToolCall

from nv_eval.adapters.base import AppResponse, BaseAdapter


class AUTResponseError(RuntimeError):
    """The application response could not be used for evaluation."""


class AUTTestDataAdapter(BaseAdapter):
    """Send test inputs to an HTTP AUT and normalize its response."""

    name = "aut_api"

    def __init__(
        self,
        base_url: str,
        chat_path: str = "/api/v1/chat",
        timeout_seconds: int = 180,
        api_key_env: str = "AUT_API_KEY",
        session_prefix: str = "rag-eval",
        request_fields: dict[str, str | None] | None = None,
        response_fields: dict[str, str | None] | None = None,
        session: requests.Session | None = None,
    ):
        self.base_url = os.getenv("AUT_BASE_URL", base_url).rstrip("/")
        self.chat_path = os.getenv("AUT_CHAT_PATH", chat_path)
        self.timeout_seconds = int(os.getenv("AUT_TIMEOUT_SECONDS", str(timeout_seconds)))
        self.session_prefix = session_prefix
        self.request_fields = {
            "question": "question",
            "session_id": "session_id",
            **(request_fields or {}),
        }
        self.response_fields = {
            "answer": "answer",
            "session_id": "session_id",
            "retrieval_context": "retrieved_context",
            "tool_calls": "tool_calls",
            "tool_results": "tool_results",
            "tool_call_name": "name",
            "tool_call_arguments": "args",
            **(response_fields or {}),
        }
        self.session = session or requests.Session()
        api_key = os.getenv(api_key_env) if api_key_env else None
        if api_key:
            self.session.headers.update({"Authorization": f"Bearer {api_key}"})

        if not self.base_url:
            raise ValueError("adapter.aut_api.base_url must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("adapter.aut_api.timeout_seconds must be positive")
        question_field = self.request_fields.get("question")
        if not isinstance(question_field, str) or not question_field:
            raise ValueError("adapter.aut_api.request_fields.question must be configured")
        self.question_field = question_field
        if not self.response_fields.get("answer"):
            raise ValueError("adapter.aut_api.response_fields.answer must be configured")

    @staticmethod
    def get_path(data: Any, path: str | None, default: Any = None) -> Any:
        if not path:
            return default

        value = data
        for key in path.split("."):
            if isinstance(value, Mapping):
                value = value.get(key, default)
            elif isinstance(value, list) and key.isdigit():
                index = int(key)
                value = value[index] if index < len(value) else default
            else:
                return default
            if value is None:
                return default
        return value

    @classmethod
    def normalize_context(cls, value: Any) -> list[str] | None:
        if value is None:
            return None
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, Mapping):
            content = value.get("content") or value.get("page_content") or value.get("text")
            return [str(content)] if content else []
        if isinstance(value, list):
            normalized = []
            for item in value:
                chunks = cls.normalize_context(item)
                if chunks:
                    normalized.extend(chunks)
            return normalized
        return [str(value)]

    def _build_request(self, question: str, test_case_id: str | None) -> dict[str, str]:
        payload = {self.question_field: question}
        session_field = self.request_fields.get("session_id")
        if session_field:
            suffix = f"{test_case_id}-{uuid4().hex}" if test_case_id else uuid4().hex
            payload[session_field] = f"{self.session_prefix}-{suffix}"
        return payload

    def _tool_calls(self, body: dict[str, Any], test_case_id: str) -> list[ToolCall] | None:
        path = self.response_fields.get("tool_calls")
        missing = object()
        calls = self.get_path(body, path, missing)
        if calls is missing or calls is None:
            return None
        if not isinstance(calls, list):
            raise AUTResponseError(f"AUT tool calls for {test_case_id} must be a JSON array")

        result = []
        for index, call in enumerate(calls):
            name = self.get_path(call, self.response_fields.get("tool_call_name"))
            arguments = self.get_path(call, self.response_fields.get("tool_call_arguments"))
            if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
                raise AUTResponseError(
                    f"AUT tool call {index} for {test_case_id} must provide a tool name and object arguments; "
                    "configure adapter.aut_api.response_fields.tool_call_name and "
                    "tool_call_arguments to match the AUT response"
                )
            result.append(ToolCall(name=name, input_parameters=arguments))
        return result

    def ask(self, input: str, *, test_case_id: str | None = None) -> AppResponse:
        case_id = test_case_id or "(no test id)"
        url = f"{self.base_url}/{self.chat_path.lstrip('/')}"
        payload = self._build_request(input, test_case_id)
        started = time.perf_counter()
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as error:
            raise AUTResponseError(f"AUT request failed for {case_id}: {error}") from error

        try:
            body = response.json()
        except ValueError as error:
            raise AUTResponseError(f"AUT returned invalid JSON for {case_id}") from error
        if not isinstance(body, dict):
            raise AUTResponseError(f"AUT response for {case_id} must be a JSON object")

        answer = self.get_path(body, self.response_fields.get("answer"))
        if not isinstance(answer, str) or not answer.strip():
            raise AUTResponseError(
                f"AUT response for {case_id} has no non-empty answer at "
                f"{self.response_fields.get('answer')!r}"
            )

        session_path = self.response_fields.get("session_id")
        session_id = self.get_path(body, session_path)
        if session_path and (not isinstance(session_id, str) or not session_id.strip()):
            raise AUTResponseError(f"AUT response for {case_id} has no session ID at {session_path!r}")

        retrieval_context_raw = self.get_path(body, self.response_fields.get("retrieval_context"))
        tool_calls_raw = self.get_path(body, self.response_fields.get("tool_calls"))
        return AppResponse(
            actual_output=answer,
            retrieval_context=self.normalize_context(retrieval_context_raw),
            tools_called=self._tool_calls(body, case_id),
            latency_ms=(time.perf_counter() - started) * 1000,
            raw=body,
            session_id=session_id,
            question=input,
            tool_results=self.get_path(body, self.response_fields.get("tool_results")),
            retrieval_context_raw=retrieval_context_raw,
            tool_calls_raw=tool_calls_raw,
        )
