"""Allure reporting integration.

Puts the evidence into the Allure report: the exchange for each golden, a table of every metric, and the run
metadata (architecture decisions 11 and 12). SK-07's gate calls attach_exchange and attach_metric_table;
tests/conftest.py calls write_run_metadata once per run. Module docstring's first line: Lalit Gupta's scaffold.

`import allure` below is an absolute import, so it loads the allure-python-commons API that allure-pytest
installs, not this file (whose full name is nv_eval.reporting.allure).
"""

import html
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import allure

from nv_eval.config import ROOT

_COLUMNS = ("Metric", "Score", "Threshold", "Status", "Reason")


def attach_exchange(golden, response) -> None:
    """Title the test with the golden id, tag it, and attach what went in and what came back."""
    allure.dynamic.title(golden.name)
    meta = golden.additional_metadata or {}  # a Golden built outside the loader can have no metadata at all
    tags = [f"{key}:{meta[key]}" for key in ("category", "priority") if meta.get(key)]
    tags += list(meta.get("tags") or [])  # RAG-003 has no tags in the file
    if tags:
        allure.dynamic.tag(*tags)
    allure.attach(golden.input, name="Input", attachment_type=allure.attachment_type.TEXT)
    if response.question is not None:
        allure.attach(response.question, name="AUT question", attachment_type=allure.attachment_type.TEXT)
    if response.session_id is not None:
        allure.attach(response.session_id, name="Session ID", attachment_type=allure.attachment_type.TEXT)
    if isinstance(response.raw, dict):
        _attach_json(response.raw, name="AUT raw response")
    allure.attach(response.actual_output, name="Actual output", attachment_type=allure.attachment_type.TEXT)
    if golden.expected_output is not None:  # optional in a golden
        allure.attach(golden.expected_output, name="Expected output", attachment_type=allure.attachment_type.TEXT)
    if response.tool_calls_raw is not None:
        _attach_json(response.tool_calls_raw, name="Actual tool calls")
    elif response.tools_called is not None:
        _attach_json(
            [tool.model_dump(mode="json") for tool in response.tools_called],
            name="Actual tool calls",
        )
    reference_steps = meta.get("reference_steps")
    if reference_steps is not None:
        _attach_json(reference_steps, name="Reference steps")
    if response.tool_results is not None:
        _attach_json(response.tool_results, name="Actual tool results")
    elif isinstance(response.raw, dict) and "tool_results" in response.raw:
        _attach_json(response.raw["tool_results"], name="Actual tool results")
    retrieval_context = (
        response.retrieval_context_raw if response.retrieval_context_raw is not None else response.retrieval_context
    )
    if retrieval_context is not None:
        allure.attach(
            json.dumps(retrieval_context, indent=2, ensure_ascii=False),
            name="Retrieval context",
            attachment_type=allure.attachment_type.JSON,
        )


def _attach_json(value, name: str) -> None:
    allure.attach(
        json.dumps(value, indent=2, ensure_ascii=False),
        name=name,
        attachment_type=allure.attachment_type.JSON,
    )


def attach_metric_table(rows: list[dict]) -> None:
    """One HTML table, Metric | Score | Threshold | Status | Reason. Every cell is escaped."""
    header = "".join(f"<th>{name}</th>" for name in _COLUMNS)
    body = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(text)}</td>"
            for text in (
                _text(row.get("metric")),
                "" if row.get("score") is None else f"{row['score']:.2f}",
                _text(row.get("threshold")),
                _text(row.get("status")),
                _text(row.get("reason")),
            )
        )
        + "</tr>"
        for row in rows
    )
    table = f'<table border="1" cellpadding="4"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'
    allure.attach(table, name="Metric results", attachment_type=allure.attachment_type.HTML)


def write_run_metadata(results_dir, adapter: str, judge: str) -> dict:
    """Write git_sha, deepeval, adapter and judge to environment.properties (the report's Environment panel)."""
    metadata = {"git_sha": _git_sha(), "deepeval": version("deepeval"), "adapter": adapter, "judge": judge}
    path = Path(results_dir)
    path.mkdir(parents=True, exist_ok=True)
    lines = "".join(f"{key}={value}\n" for key, value in metadata.items())
    (path / "environment.properties").write_text(lines, encoding="utf-8", newline="\n")
    return metadata


def _text(value) -> str:
    return "" if value is None else str(value)


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):  # git not installed, not a repo, or hung
        return "unknown"
    return result.stdout.strip() or "unknown"
