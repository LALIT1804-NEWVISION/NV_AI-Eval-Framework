"""Registry for evaluation metric builders.

Module docstring line above from Lalit Gupta's 13 Nov scaffold. SK-06 fills it in: this is the one place that turns a
metric name into a ready DeepEval metric, with its pass mark taken from config (architecture decisions 5 and 13).
Each metric builder lives in its own module and registers itself with @register_metric. Area modules import those
builders; this file imports no metric modules, so adding a metric does not require changing the registry.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # for type hints only; nothing from DeepEval is imported when the program runs
    from deepeval.metrics import BaseMetric

_BUILDERS: dict[str, Callable] = {}  # metric name -> builder (judge, threshold) -> BaseMetric

CATEGORY_METRICS = {
    "adversarial": ("prompt_injection_resistance", "sensitive_data_leakage"),
    "reasoning": ("reasoning_quality", "answer_correctness"),
    "unclear": ("clarification_quality", "assumption_control"),
}


def register_metric(name: str):
    """Decorator for a builder: @register_metric("faithfulness") above def _faithfulness(judge, threshold).

    register_metric(name) returns the decorator. Python calls it with the builder right after the def runs, at import
    time: it stores the builder and returns it unchanged. The builder itself runs only in build_metrics()."""

    def decorate(builder: Callable) -> Callable:
        if name in _BUILDERS:
            first = _BUILDERS[name]
            raise ValueError(
                f"Metric {name!r} is already registered by {first.__module__}.{first.__qualname__}; "
                f"each metric name must be registered once"
            )
        _BUILDERS[name] = builder
        return builder

    return decorate


def registered_metrics() -> list[str]:
    """Names of every registered metric, sorted. SK-05's loader checks goldens' metric names against this."""
    return sorted(_BUILDERS)


def build_metrics(names: list[str], judge, thresholds: dict[str, float]) -> list["BaseMetric"]:
    """Build each named metric with the judge and its pass mark from config (settings["thresholds"]).

    Every name is checked before any metric is built. There is no default pass mark: a metric without a threshold in
    config is an error, not a silent 0.5."""
    registered = ", ".join(registered_metrics()) or "(none)"
    for name in names:
        if name not in _BUILDERS:
            raise KeyError(f"Unknown metric {name!r}. Registered metrics: {registered}")
        if name not in thresholds:
            raise KeyError(
                f"No threshold for metric {name!r} under 'thresholds:' in config. "
                f"Thresholds set: {', '.join(sorted(thresholds)) or '(none)'}. Registered metrics: {registered}"
            )
    return [_BUILDERS[name](judge, thresholds[name]) for name in names]


def build_category_metric(category: str, metric: str, judge, thresholds: dict[str, float]):
    """Build the record's metric only when it is allowed for its fixed category."""
    validate_category_metric(category, metric)
    return build_metrics([metric], judge, thresholds)[0]


def validate_category_metric(category: str, metric: str) -> None:
    """Reject dataset metric selections that do not match the fixed category map."""
    allowed = CATEGORY_METRICS.get(category)
    if allowed is None:
        known = ", ".join(sorted(CATEGORY_METRICS))
        raise ValueError(f"Unknown metric category {category!r}. Known categories: {known}")
    if metric not in allowed:
        allowed_names = ", ".join(allowed)
        raise ValueError(
            f"Metric {metric!r} is not allowed for category {category!r}. Allowed metrics: {allowed_names}"
        )
