"""Evaluation gate and pass/fail decisions.

The only code that calls assert_test (architecture decision 5). check() turns metric scores into one of three outcomes:
Pass (returns the metric rows), Fail (a score below its threshold: DeepEval's AssertionError passes through, Allure
"failed") or Error (a metric could not run: the original exception is re-raised unchanged, Allure "broken"). Every
outcome attaches the metric table. Fail vs Error and the "not run" rows come from Ankit Mishra's review.
Module docstring's first line: Lalit Gupta's scaffold.
"""

from deepeval import assert_test
from deepeval.dataset import Golden
from deepeval.test_case import LLMTestCase
from tenacity import RetryError

from nv_eval.adapters.base import AppResponse
from nv_eval.reporting import allure as report
from nv_eval.reporting.run_history import record_metric_rows


def build_test_case(golden: Golden, response: AppResponse) -> LLMTestCase:
    """The golden (written before the run) plus the app's response (which only exists after it)."""
    metadata = {}
    golden_metadata = golden.additional_metadata or {}
    if "reference_steps" in golden_metadata:
        metadata["reference_steps"] = golden_metadata["reference_steps"]
    if response.tool_results is not None:
        metadata["tool_results"] = response.tool_results
    elif isinstance(response.raw, dict) and "tool_results" in response.raw:
        metadata["tool_results"] = response.raw["tool_results"]

    return LLMTestCase(
        input=golden.input,
        expected_output=golden.expected_output,
        context=golden.context,
        actual_output=response.actual_output,
        retrieval_context=response.retrieval_context,
        tools_called=response.tools_called,
        metadata=metadata or None,
        name=golden.name,
    )


def metric_rows(metrics, error=None) -> list[dict]:
    """One row per metric: {metric, score, threshold, status, reason}. Status is Pass, Fail or Error.

    Under run_async=False metrics run in order and the first one that raises stops the rest, so only the first
    unscored metric gets the exception's text; every later unscored metric never ran.
    """
    rows = []
    errored = None  # name of the first metric without a score
    for m in metrics:
        name = m.__name__
        if m.score is not None:
            status, reason = ("Pass" if m.success else "Fail"), m.reason
        elif errored is None:
            errored = name
            status = "Error"
            reason = _error_text(error) if error is not None else (m.error or "not scored")
        else:
            status, reason = "Error", f"not run: stopped after {errored} errored"
        rows.append({"metric": name, "score": m.score, "threshold": m.threshold, "status": status, "reason": reason})
    return rows


def check(golden, response, metrics) -> list[dict]:
    """Pass returns the rows. Fail raises DeepEval's AssertionError. Error re-raises the original exception."""
    if not metrics:
        raise ValueError(f"{golden.name}: no metrics to check; a test with no metrics can't fail")
    for m in metrics:  # a reused metric object must not carry an old score
        m.score, m.success, m.reason = None, None, None
    report.attach_exchange(golden, response)
    error = None
    try:
        assert_test(build_test_case(golden, response), metrics, run_async=False)
    except AssertionError:
        raise  # Fail: a score below its threshold
    except Exception as exc:  # Error: the check did not run
        error = exc
        raise  # unchanged, so Allure marks it "broken"
    finally:
        rows = metric_rows(metrics, error)
        record_metric_rows(golden, rows)
        report.attach_metric_table(rows)
    return rows


def _error_text(error: Exception) -> str:
    """The exception's type and text. A judge timeout arrives as tenacity's RetryError, whose own text is only
    "RetryError[<Future at 0x... raised ReadTimeout>]", so show the last attempt's exception instead."""
    if isinstance(error, RetryError):
        cause = error.last_attempt.exception()
        if cause is not None:
            return f"{type(cause).__name__}: {cause} (RetryError after {error.last_attempt.attempt_number} attempts)"
    return f"{type(error).__name__}: {error}"
