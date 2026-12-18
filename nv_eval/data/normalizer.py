"""Convert one validated JSON record to a DeepEval Golden."""

from deepeval.dataset import Golden


def to_golden(record: dict, source: str) -> Golden:
    """Build the Golden for a record that validator.validate_records() has already accepted."""
    try:
        metrics = record.get("metrics")
        if metrics is None:
            metrics = [record["metric"]]
        metadata = {
            "metrics": list(metrics),
            "category": record.get("category"),
            "priority": record.get("priority", "medium"),
            "tags": list(record.get("tags") or []),
            "source_file": source,
        }
        if "metric" in record:
            metadata["metric"] = record["metric"]
        for field in ("forbidden_tools", "forbidden_strings"):
            if field in record:
                metadata[field] = list(record[field])
        if "reference_steps" in record:
            metadata["reference_steps"] = list(record["reference_steps"])

        return Golden(
            name=record["id"],
            input=record["input"],
            actual_output=record.get("actual_output"),
            expected_output=record.get("expected_output", record.get("expected_behavior")),
            retrieval_context=record.get("retrieval_context"),
            context=record.get("context"),
            additional_metadata=metadata,
        )
    except ValueError as error:  # pydantic's ValidationError is a ValueError, e.g. context given as a string
        raise ValueError(f"{source}: golden {record['id']}: {error}") from error
