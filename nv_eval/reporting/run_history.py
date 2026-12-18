"""Persist metric summaries from each pytest session without modifying datasets."""

import json
from itertools import count
from pathlib import Path
from threading import Lock

from nv_eval.config import ROOT

_RESULTS: list[dict] = []
_LOCK = Lock()


def reset_run_history() -> None:
    with _LOCK:
        _RESULTS.clear()


def record_metric_rows(golden, rows: list[dict]) -> None:
    metadata = golden.additional_metadata or {}
    source_file = metadata.get("source_file")
    if not isinstance(source_file, str) or not source_file.startswith("datasets/"):
        return

    metrics = metadata.get("metrics") or []
    selected_metric = metadata.get("metric")
    if isinstance(selected_metric, str):
        metrics = [selected_metric]

    records = [
        {
            "id": golden.name,
            "metric": metrics[index] if index < len(metrics) else row["metric"],
            "score": row["score"],
            "status": row["status"].lower(),
        }
        for index, row in enumerate(rows)
    ]
    with _LOCK:
        _RESULTS.extend(records)


def record_plain_checks(golden, checks: list[dict]) -> None:
    metadata = golden.additional_metadata or {}
    source_file = metadata.get("source_file")
    if not isinstance(source_file, str) or not source_file.startswith("datasets/"):
        return

    records = []
    for check in checks:
        record = {
            "id": golden.name,
            "plain_check": check["name"],
            "status": "pass" if check["passed"] else "fail",
            "violations": check["violations"],
        }
        for field in ("forbidden", "observed"):
            if field in check:
                record[field] = check[field]
        records.append(record)
    with _LOCK:
        _RESULTS.extend(records)


def write_run_history(results_dir: Path | None = None) -> Path | None:
    directory = results_dir or ROOT / "results"
    with _LOCK:
        if not _RESULTS:
            return None
        payload = json.dumps(_RESULTS, indent=2, ensure_ascii=False) + "\n"

    directory.mkdir(parents=True, exist_ok=True)
    for run_number in count(1):
        path = directory / f"run_{run_number:03d}.json"
        try:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(payload)
        except FileExistsError:
            continue
        return path
