"""Loss and phase scoring selectors shared by evaluation protocols."""

from dataclasses import dataclass, field
from typing import Any, Literal


class Scoring:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Scoring"
        loss: str = "MSE"
        # Rounds without a better validation score before training stops; 0 never stops.
        patience: int = 0
        # Metric whose best value picks the checkpoint; empty selects by `loss`. A
        # named metric also keeps the later of equal scores, as TSLib's EarlyStopping.
        selection_metric: str = ""
        # How clients weigh in that score: "pooled" over every scored value, or "client"
        # for the plain mean of client scores, where each client counts the same.
        selection_average: Literal["pooled", "client"] = "pooled"
        # The historical benchmark protocol: pick the checkpoint on the TEST fold
        # instead of validation. The reported test score is then optimistically
        # biased and is no evidence of generalization. Needs a split without
        # validation; never enable it for a result presented as clean.
        leaky_test_selection: bool = False
        # Score every `interval` rounds and always the last one (CSDI's official code
        # samples only after training); skipped rounds log no metrics.
        interval: int = 1
        metrics: dict[str, tuple[str, ...]] = field(
            default_factory=lambda: {"validation": ("MAE",), "test": ("MAE",)}
        )
        # Config values per loss or metric name, e.g. {"BinaryCrossEntropy": {"positive_weight": 2}}.
        metric_options: dict[str, dict[str, Any]] = field(default_factory=dict)


def metric_config(
    *, metric_type: Any, name: str, options: dict[str, dict[str, Any]]
) -> Any:
    """`metric_type`'s config with the values `options` gives its name (any case)."""
    values = next(
        (value for key, value in options.items() if key.lower() == name.lower()), {}
    )
    return metric_type.Config(**values)
