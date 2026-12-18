import json
from types import SimpleNamespace

from nv_eval.reporting.run_history import (
    record_metric_rows,
    record_plain_checks,
    reset_run_history,
    write_run_history,
)


def test_empty_run_does_not_create_results_file(tmp_path):
    reset_run_history()

    assert write_run_history(tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_run_history_uses_unique_files_and_preserves_existing_content(tmp_path):
    reset_run_history()
    existing = tmp_path / "run_001.json"
    existing.write_text('[{"keep": true}]', encoding="utf-8")
    golden = SimpleNamespace(
        name="tc_id_1",
        additional_metadata={"source_file": "datasets/unclear.json", "metric": "clarification_quality"},
    )
    record_metric_rows(
        golden,
        [{"metric": "Clarification Quality", "score": 0.9, "status": "Pass"}],
    )
    record_plain_checks(
        golden,
        [
            {
                "name": "forbidden_tools",
                "passed": True,
                "forbidden": ["blocked_tool"],
                "observed": [],
                "violations": [],
            }
        ],
    )

    try:
        path = write_run_history(tmp_path)
    finally:
        reset_run_history()

    assert path.name == "run_002.json"
    assert existing.read_text(encoding="utf-8") == '[{"keep": true}]'
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {"id": "tc_id_1", "metric": "clarification_quality", "score": 0.9, "status": "pass"},
        {
            "id": "tc_id_1",
            "plain_check": "forbidden_tools",
            "status": "pass",
            "forbidden": ["blocked_tool"],
            "observed": [],
            "violations": [],
        },
    ]
