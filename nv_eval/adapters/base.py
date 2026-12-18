"""Shared interface for application adapters.

An adapter is the only code that talks to the app under test (architecture decision 3).
Each adapter turns the app's reply into one AppResponse; the gate (SK-07) builds the test case from it.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from deepeval.test_case import ToolCall


@dataclass
class AppResponse:
    """What the app under test returned for one input."""

    actual_output: str
    retrieval_context: list[str] | None = None  # REAL retrieved chunks, or None
    tools_called: list[ToolCall] | None = None  # deepeval.test_case.ToolCall
    latency_ms: float | None = None
    raw: Any = None  # untouched reply, for debugging
    session_id: str | None = None
    question: str | None = None
    tool_results: Any = None
    retrieval_context_raw: Any = None
    tool_calls_raw: Any = None


class BaseAdapter(ABC):
    """One subclass per app. Config picks the subclass by its `name`."""

    name: str

    @abstractmethod
    def ask(self, input: str, *, test_case_id: str | None = None) -> AppResponse:
        """Send one input to the app and return its reply as an AppResponse."""
