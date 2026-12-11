"""Convert one validated JSON record to a DeepEval Golden."""

from deepeval.dataset import Golden


def to_golden(record: dict, source: str) -> Golden:
    """Build the Golden for a record that validator.validate_records() has already accepted."""
    try:
        metadata = {
            "metrics": list(record["metrics"]),
            "category": record.get("category"),
            "priority": record.get("priority", "medium"),
            "tags": list(record.get("tags") or []),
            "source_file": source,
        }
        if "reference_steps" in record:
            metadata["reference_steps"] = list(record["reference_steps"])

        return Golden(
            name=record["id"],
            input=record["input"],
            actual_output=record.get("actual_output"),
            expected_output=record.get("expected_output"),
            retrieval_context=record.get("retrieval_context"),
            context=record.get("context"),
            additional_metadata=metadata,
        )
    except ValueError as error:  # pydantic's ValidationError is a ValueError, e.g. context given as a string
        raise ValueError(f"{source}: golden {record['id']}: {error}") from error
