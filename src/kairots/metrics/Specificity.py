"""Mergeable binary specificity over class scores (positive class 1).

Specificity is `TN / (TN + FP)`.
It is undefined (NaN) when there are no negative labels."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class Specificity:
    GROUP = "Classification > Predicted class"
    ROLES = ("metric",)
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "max"

    # True negatives, false positives.
    counts: Tensor | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "Specificity"

    def __init__(self, *, config: Config | None = None) -> None:
        self.counts = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        if prediction.shape[-1] != 2:
            raise ValueError("Specificity needs two class scores")
        positive = prediction.argmax(dim=-1).bool()
        target = target.bool()
        value = torch.stack([(~positive & ~target).sum(), (positive & ~target).sum()])
        self.counts = value if self.counts is None else self.counts + value

    def merge(self, *, other: "Specificity") -> None:
        if other.counts is not None:
            self.counts = (
                other.counts if self.counts is None else self.counts + other.counts
            )

    def compute(self) -> float:
        if self.counts is None:
            raise ValueError("Specificity has no observations")
        true_negative, false_positive = self.counts.double()
        denominator = true_negative + false_positive
        if denominator == 0:
            return float("nan")
        return float((true_negative / denominator).item())
