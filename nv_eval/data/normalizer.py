"""One validated golden record to a DeepEval Golden (SK-05 step 3). Private to nv_eval.data: import from loader.

Split out of loader.py after the 25 Nov review of Lalit Gupta's data-layer diagram. DeepEval 4.1.5's Golden has no
id field, and Golden(id=...) is accepted and silently dropped, so the id goes to Golden.name. Our own fields go to
additional_metadata. notes is for reviewers only and stays in the file.
"""

from deepeval.dataset import Golden


def to_golden(record: dict, source: str) -> Golden:
    """Build the Golden for a record that validator.validate_records() has already accepted."""
    try:
        return Golden(
            name=record["id"],
            input=record["input"],
            expected_output=record.get("expected_output"),
            context=record.get("context"),
            additional_metadata={
                "metrics": list(record["metrics"]),
                "category": record.get("category"),
                "priority": record.get("priority", "medium"),
                "tags": list(record.get("tags") or []),
                "source_file": source,
            },
        )
    except ValueError as error:  # pydantic's ValidationError is a ValueError, e.g. context given as a string
        raise ValueError(f"{source}: golden {record['id']}: {error}") from error
