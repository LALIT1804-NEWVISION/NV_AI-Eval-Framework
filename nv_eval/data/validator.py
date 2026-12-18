"""Rejection rules for golden files (SK-05 step 2). Private to nv_eval.data: import from nv_eval.data.loader.

Split out of loader.py after the 25 Nov review of Lalit Gupta's data-layer diagram. The rules are the ones in the
tasks doc, unchanged: every check raises ValueError naming the file and the golden, so a bad golden stops the run at
collection.
"""

from nv_eval.metrics.registry import CATEGORY_METRICS

ALLOWED_KEYS = frozenset(
    {
        "id",
        "input",
        "actual_output",
        "expected_output",
        "expected_behavior",
        "retrieval_context",
        "reference_steps",
        "metric",
        "context",
        "forbidden_tools",
        "forbidden_strings",
        "metrics",
        "category",
        "priority",
        "tags",
        "notes",
    }
)

PRIORITIES = ("high", "medium", "low")


def validate_records(
    records,
    source: str,
    metric_names: set[str] | None = None,
    *,
    allow_missing_runtime_fields: bool = False,
) -> None:
    """Check every record of one file. source is the file as shown in messages.

    Only ids inside this file are compared; the "every dataset loads" test checks ids across files."""
    if not isinstance(records, list):
        raise ValueError(f"{source}: the top level must be a JSON list of goldens, got {type(records).__name__}")
    seen: set[str] = set()
    for index, record in enumerate(records, start=1):
        golden_id = _check_id(record, index, source)
        where = f"{source}: golden {golden_id}"
        if golden_id in seen:
            raise ValueError(f"{where}: id is repeated in this file; every id must be unique")
        seen.add(golden_id)
        _check_keys(record, where)
        _check_input(record, where)
        _check_actual_output(record, where)
        _check_expected_output(record, where)
        _check_expected_behavior(record, where)
        _check_retrieval_context(record, where)
        _check_reference_steps(record, where)
        _check_priority(record, where)
        _check_tags(record, where)
        _check_forbidden_values(record, where)
        _check_metrics(record, where, metric_names)
        _check_metric_evidence(record, where, allow_missing_runtime_fields)


def _check_id(record, index: int, source: str) -> str:
    if not isinstance(record, dict):
        raise ValueError(f"{source}: golden #{index} must be a JSON object, got {type(record).__name__}")
    golden_id = record.get("id")
    if not isinstance(golden_id, str) or not golden_id.strip():
        raise ValueError(f"{source}: golden #{index} has no id; add a permanent id such as RAG-004")
    return golden_id


def _check_keys(record: dict, where: str) -> None:
    unknown = sorted(set(record) - ALLOWED_KEYS)
    if unknown:
        message = f"{where}: unknown key(s) {unknown}. Allowed: {sorted(ALLOWED_KEYS)}."
        raise ValueError(message)


def _check_input(record: dict, where: str) -> None:
    value = record.get("input")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: input is missing or empty")


def _check_actual_output(record: dict, where: str) -> None:
    if "actual_output" in record and (
        not isinstance(record["actual_output"], str) or not record["actual_output"].strip()
    ):
        raise ValueError(f"{where}: actual_output must be a non-empty string")


def _check_expected_output(record: dict, where: str) -> None:
    if "expected_output" in record and (
        not isinstance(record["expected_output"], str) or not record["expected_output"].strip()
    ):
        raise ValueError(f"{where}: expected_output must be a non-empty string")


def _check_expected_behavior(record: dict, where: str) -> None:
    if "expected_behavior" in record and (
        not isinstance(record["expected_behavior"], str) or not record["expected_behavior"].strip()
    ):
        raise ValueError(f"{where}: expected_behavior must be a non-empty string")


def _check_retrieval_context(record: dict, where: str) -> None:
    if "retrieval_context" not in record:
        return
    context = record["retrieval_context"]
    if not isinstance(context, list) or not all(isinstance(item, str) and item.strip() for item in context):
        raise ValueError(f"{where}: retrieval_context must be a list of non-empty strings")


def _check_reference_steps(record: dict, where: str) -> None:
    if "reference_steps" not in record:
        return
    steps = record["reference_steps"]
    if not isinstance(steps, list) or not steps or not all(isinstance(step, str) and step.strip() for step in steps):
        raise ValueError(f"{where}: reference_steps must be a non-empty list of non-empty strings")


def _check_priority(record: dict, where: str) -> None:
    if "priority" in record and record["priority"] not in PRIORITIES:
        raise ValueError(f"{where}: priority {record['priority']!r} must be one of {', '.join(PRIORITIES)}")


def _check_tags(record: dict, where: str) -> None:
    tags = record.get("tags")
    if tags is not None and not (isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)):
        raise ValueError(f'{where}: tags must be a list of strings, such as ["iphone"], got {tags!r}')


def _check_forbidden_values(record: dict, where: str) -> None:
    for field in ("forbidden_tools", "forbidden_strings"):
        values = record.get(field)
        if values is not None and not (
            isinstance(values, list) and all(isinstance(value, str) and value.strip() for value in values)
        ):
            raise ValueError(f"{where}: {field} must be a list of non-empty strings")


def _check_metrics(record: dict, where: str, metric_names: set[str] | None) -> None:
    if "metric" in record:
        if "metrics" in record:
            raise ValueError(f"{where}: use either 'metric' or 'metrics', not both")
        metric = record["metric"]
        if not isinstance(metric, str) or not metric.strip():
            raise ValueError(f"{where}: metric must be a non-empty metric name")
        category = record.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{where}: metric requires a non-empty category")
        allowed = CATEGORY_METRICS.get(category)
        if allowed is None:
            raise ValueError(
                f"{where}: category {category!r} is not registered. "
                f"Known categories: {', '.join(sorted(CATEGORY_METRICS))}"
            )
        if metric not in allowed:
            raise ValueError(
                f"{where}: metric {metric!r} is not allowed for category {category!r}; "
                f"allowed metrics: {', '.join(allowed)}"
            )
        metrics = [metric]
    else:
        metrics = record.get("metrics")
    if not isinstance(metrics, list) or not metrics or not all(isinstance(name, str) for name in metrics):
        raise ValueError(
            f"{where}: metrics must be a non-empty list of metric names; a golden with no metric can never fail"
        )
    if metric_names is None:
        return
    known = ", ".join(sorted(metric_names)) or "(none)"
    unknown = [name for name in metrics if name not in metric_names]
    if unknown:
        raise ValueError(f"{where}: metric(s) {unknown} are not registered. Registered metrics: {known}")
    tag_metrics = [tag for tag in record.get("tags") or [] if tag in metric_names]
    if tag_metrics:
        raise ValueError(f"{where}: tag(s) {tag_metrics} are metric names; put metrics in metrics, not tags")


def _check_metric_evidence(record: dict, where: str, allow_missing_runtime_fields: bool = False) -> None:
    metrics = [record["metric"]] if "metric" in record else record["metrics"]
    if "metric" in record and not record.get("expected_behavior"):
        raise ValueError(f"{where}: metric records require expected_behavior")
    if "task_completion" in metrics and not record.get("expected_output"):
        raise ValueError(f"{where}: task_completion requires expected_output")
    rag_metrics = {"answer_relevancy", "contextual_precision", "contextual_recall", "faithfulness"}
    if rag_metrics.intersection(metrics) and not record.get("actual_output") and not allow_missing_runtime_fields:
        raise ValueError(f"{where}: RAG metrics require actual_output")
    if {"contextual_precision", "contextual_recall"}.intersection(metrics):
        if not record.get("expected_output"):
            raise ValueError(f"{where}: contextual_precision and contextual_recall require expected_output")
        if "retrieval_context" not in record and not allow_missing_runtime_fields:
            raise ValueError(f"{where}: contextual_precision and contextual_recall require retrieval_context")
    if "faithfulness" in metrics and "retrieval_context" not in record and not allow_missing_runtime_fields:
        raise ValueError(f"{where}: faithfulness requires retrieval_context")
    if "plan_adherence" in metrics and "reference_steps" not in record:
        raise ValueError(f"{where}: plan_adherence requires reference_steps")
