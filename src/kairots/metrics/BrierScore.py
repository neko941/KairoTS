"""Brier score of a binary classifier: the mean squared gap between the positive-class probability and the 0/1 label.

Brier, Monthly Weather Review 1950; this is the one-probability form, half of the original two-class sum."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._mean import add, mean, merge


@dataclass(kw_only=True)
class BrierScore:
    GROUP = "Classification > Calibration"
    ROLES = ("metric",)
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "min"

    total: Tensor | None = None
    count: Tensor | int | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "BrierScore"

    def __init__(self, *, config: Config | None = None) -> None:
        self.total = None
        self.count = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        if prediction.shape[-1] != 2:
            raise ValueError("BrierScore needs two class scores")
        positive = prediction.double().softmax(dim=-1)[..., 1]
        gaps = (positive - target.double()).square()
        add(metric=self, total=gaps.sum(), count=target.numel())

    def merge(self, *, other: "BrierScore") -> None:
        merge(metric=self, other=other)

    def compute(self) -> float:
        return mean(metric=self)
