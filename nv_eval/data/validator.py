"""Rejection rules for golden files (SK-05 step 2). Private to nv_eval.data: import from nv_eval.data.loader.

Split out of loader.py after the 25 Nov review of Lalit Gupta's data-layer diagram. The rules are the ones in the
tasks doc, unchanged: every check raises ValueError naming the file and the golden, so a bad golden stops the run at
collection.
"""

ALLOWED_KEYS = frozenset(
    {"id", "input", "expected_output", "context", "metrics", "category", "priority", "tags", "notes"}
)
PRIORITIES = ("high", "medium", "low")


def validate_records(records, source: str, metric_names: set[str] | None = None) -> None:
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
        _check_priority(record, where)
        _check_tags(record, where)
        _check_metrics(record, where, metric_names)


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
        if "retrieval_context" in unknown:
            message += " retrieval_context comes from the app at run time, never from the file."
        raise ValueError(message)


def _check_input(record: dict, where: str) -> None:
    value = record.get("input")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: input is missing or empty")


def _check_priority(record: dict, where: str) -> None:
    if "priority" in record and record["priority"] not in PRIORITIES:
        raise ValueError(f"{where}: priority {record['priority']!r} must be one of {', '.join(PRIORITIES)}")


def _check_tags(record: dict, where: str) -> None:
    tags = record.get("tags")
    if tags is not None and not (isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)):
        raise ValueError(f'{where}: tags must be a list of strings, such as ["iphone"], got {tags!r}')


def _check_metrics(record: dict, where: str, metric_names: set[str] | None) -> None:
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
