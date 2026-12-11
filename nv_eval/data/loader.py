"""JSON evaluation dataset loading.

Module docstring line above from Lalit Gupta's 13 Nov scaffold. SK-05 fills it in: this file is the only public
surface of nv_eval.data. Other tasks import load_goldens() and select() from here, never from validator.py or
normalizer.py, which are private helpers (split out after the 25 Nov review of Lalit Gupta's data-layer diagram).
Goldens are reviewed data with permanent ids (architecture decisions 6 and 10). DeepEval's own
EvaluationDataset.add_goldens_from_json_file is not used: it drops id, metrics, category, priority and tags, and it
checks no keys.
"""

import json
from collections.abc import Iterable
from pathlib import Path

from deepeval.dataset import Golden

from nv_eval.config import ROOT
from nv_eval.data.normalizer import to_golden
from nv_eval.data.validator import validate_records


def load_goldens(
    path,
    metric_names: set[str] | None = None,
    *,
    allow_missing_runtime_fields: bool = True,
) -> list[Golden]:
    """Load one golden file. Raises ValueError naming the file and the golden for any rule break.

    Runtime answer and retrieval fields may be absent from static test data. Set
    allow_missing_runtime_fields=False to validate a saved evaluation snapshot instead.
    With metric_names (normally set(registered_metrics())), every metric name is checked too, and no tag may be a
    metric name. Without it, metric names are not checked."""
    path = Path(path)
    source = _shown(path)
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{source}: not valid JSON: {error}") from error
    validate_records(records, source, metric_names, allow_missing_runtime_fields=allow_missing_runtime_fields)
    return [to_golden(record, source) for record in records]


def select(goldens, priority=None, category=None, tags=None) -> list[Golden]:
    """Keep the goldens that match every filter given; None means "don't filter on this".

    priority and category must match exactly. tags matches a golden that has at least one of them."""
    wanted_tags = _as_set(tags)
    kept = []
    for golden in goldens:
        meta = golden.additional_metadata or {}
        if priority is not None and meta.get("priority") != priority:
            continue
        if category is not None and meta.get("category") != category:
            continue
        if wanted_tags is not None and not wanted_tags & set(meta.get("tags") or []):
            continue
        kept.append(golden)
    return kept


def _as_set(tags: str | Iterable[str] | None) -> set[str] | None:
    if tags is None:
        return None
    return {tags} if isinstance(tags, str) else set(tags)  # a single string is one tag, not its letters


def _shown(path: Path) -> str:
    """The file as shown in messages and source_file: relative to the repo root with / separators, so Windows and
    Linux runs report the same text; the path as given for files outside the repo (pytest's tmp_path)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()
