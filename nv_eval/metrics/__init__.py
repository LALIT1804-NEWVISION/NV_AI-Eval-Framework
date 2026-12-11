"""Importing the package registers every metric area. Add one import per area file."""

from nv_eval.metrics import (
    agentic,  # noqa: F401  (registers its metrics)
    rag,  # noqa: F401  (registers its metrics)
)
from nv_eval.metrics.registry import build_metrics, register_metric, registered_metrics  # noqa: F401
