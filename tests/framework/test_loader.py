"""SK-05: the golden loader keeps our fields, refuses every malformed golden, and filters by priority, category, tag."""

import json

import pytest

from nv_eval.config import ROOT
from nv_eval.data.loader import load_goldens, select
from nv_eval.metrics.registry import registered_metrics

METRICS = set(registered_metrics())
BASIC = ROOT / "datasets" / "rag" / "basic.json"
GOOD = {
    "id": "T-001",
    "input": "What colors are available for the iPhone 16?",
    "metrics": ["faithfulness"],
    "tags": ["iphone"],
}


def write(tmp_path, records, name="goldens.json"):
    path = tmp_path / name
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def without(key):
    return {k: v for k, v in GOOD.items() if k != key}


def test_basic_json_maps_id_to_name_and_our_fields_to_metadata():
    goldens = load_goldens(BASIC, metric_names=METRICS)

    assert [g.name for g in goldens] == ["RAG-001", "RAG-002", "RAG-003"]
    first = goldens[0]
    assert first.input == "What iPhone 16 models are available in the store?"
    assert first.expected_output.startswith("The store offers iPhone 16")
    assert first.retrieval_context is None  # comes from the app at run time, never from the file
    assert first.additional_metadata == {
        "metrics": ["answer_relevancy", "faithfulness"],
        "category": "search_discover",
        "priority": "high",
        "tags": ["iphone", "catalog"],
        "source_file": "datasets/rag/basic.json",
    }


def test_priority_defaults_to_medium_and_tags_to_empty(tmp_path):
    golden = load_goldens(write(tmp_path, [without("tags")]), metric_names=METRICS)[0]

    assert golden.additional_metadata["priority"] == "medium"
    assert golden.additional_metadata["tags"] == []


BAD_RECORDS = {
    "no_id": ([without("id")], "has no id"),
    "duplicate_id": ([GOOD, GOOD], "id is repeated"),
    "no_input": ([without("input")], "input is missing"),
    "unknown_key_retrieval_context": ([{**GOOD, "retrieval_context": ["faked"]}], "unknown key"),
    "priority_urgent": ([{**GOOD, "priority": "urgent"}], "priority 'urgent'"),
    "tags_as_a_string": ([{**GOOD, "tags": "iphone"}], "tags must be a list of strings"),
    "no_metrics": ([without("metrics")], "metrics must be a non-empty list"),
    "empty_metrics": ([{**GOOD, "metrics": []}], "metrics must be a non-empty list"),
    "misspelt_metric": ([{**GOOD, "metrics": ["faithfullness"]}], "not registered"),
    "metric_name_in_tags": ([{**GOOD, "tags": ["faithfulness"]}], "are metric names"),
    "top_level_not_a_list": (GOOD, "top level must be a JSON list"),
}


@pytest.mark.parametrize(("records", "reason"), BAD_RECORDS.values(), ids=BAD_RECORDS.keys())
def test_bad_golden_is_refused_naming_file_and_golden(tmp_path, records, reason):
    with pytest.raises(ValueError, match=reason) as refused:
        load_goldens(write(tmp_path, records), metric_names=METRICS)

    message = str(refused.value)
    assert "goldens.json" in message
    if reason != "top level must be a JSON list":
        assert "T-001" in message or "golden #1" in message


def test_metric_names_are_only_checked_when_given(tmp_path):
    path = write(tmp_path, [{**GOOD, "metrics": ["faithfullness"]}])

    assert len(load_goldens(path)) == 1  # contract: metric_names=None means names are not checked


@pytest.fixture
def three_goldens(tmp_path):
    records = [
        {**GOOD, "id": "A", "priority": "high", "category": "catalog", "tags": ["iphone", "colour"]},
        {**GOOD, "id": "B", "priority": "medium", "category": "checkout", "tags": ["payments"]},
        {**GOOD, "id": "C", "priority": "low", "category": "catalog", "tags": []},
    ]
    return load_goldens(write(tmp_path, records), metric_names=METRICS)


def names(goldens):
    return [g.name for g in goldens]


def test_select_by_priority(three_goldens):
    assert names(select(three_goldens, priority="high")) == ["A"]


def test_select_by_category(three_goldens):
    assert names(select(three_goldens, category="catalog")) == ["A", "C"]


def test_select_by_tag_keeps_goldens_with_at_least_one(three_goldens):
    assert names(select(three_goldens, tags=["payments", "colour"])) == ["A", "B"]
    assert names(select(three_goldens, tags="iphone")) == ["A"]  # one string is one tag


def test_select_combines_filters_and_none_keeps_all(three_goldens):
    assert names(select(three_goldens, priority="low", category="catalog")) == ["C"]
    assert names(select(three_goldens, priority="high", category="checkout")) == []
    assert names(select(three_goldens)) == ["A", "B", "C"]


def test_repo_datasets_are_valid_and_ids_unique_across_files():
    seen = {}
    for path in sorted((ROOT / "datasets").rglob("*.json")):
        for g in load_goldens(path, metric_names=METRICS):
            assert g.name not in seen, f"id {g.name} is in both {seen.get(g.name)} and {path.name}"
            seen[g.name] = path.name
    assert seen, "no goldens found under datasets/"
