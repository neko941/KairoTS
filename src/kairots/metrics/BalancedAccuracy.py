"""Mergeable balanced accuracy over class scores.

Recall is computed per class from pooled counts, then averaged over the classes present in the targets.
A class absent from the targets is left out, matching scikit-learn's `balanced_accuracy_score` with its default labels."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class BalancedAccuracy:
    GROUP = "Classification > Predicted class"
    ROLES = ("metric",)
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "max"

    # Rows: true positives, target count; one column per class.
    counts: Tensor | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "BalancedAccuracy"

    def __init__(self, *, config: Config | None = None) -> None:
        self.counts = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        num_classes = prediction.shape[-1]
        predicted = prediction.argmax(dim=-1)
        value = torch.stack(
            [
                torch.bincount(target[predicted == target], minlength=num_classes),
                torch.bincount(target, minlength=num_classes),
            ]
        )
        self.counts = value if self.counts is None else self.counts + value

    def merge(self, *, other: "BalancedAccuracy") -> None:
        if other.counts is not None:
            self.counts = (
                other.counts if self.counts is None else self.counts + other.counts
            )

    def compute(self) -> float:
        if self.counts is None:
            raise ValueError("BalancedAccuracy has no observations")
        true_positive, target_count = self.counts.double()
        present = target_count > 0
        if not present.any():
            raise ValueError("BalancedAccuracy has no observations")
        return float((true_positive[present] / target_count[present]).mean().item())
