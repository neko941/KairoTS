"""Smooth L1 (Huber-style) error over scored positions, as a batch loss or mergeable metric.

Each error `e` scores `0.5 e^2 / beta` when `|e| < beta` and `|e| - 0.5 beta` otherwise, as in `torch.nn.functional.smooth_l1_loss`.
A non-finite target marks an unscored position (see `metrics/MSE.py`).
With every target finite this equals `smooth_l1_loss(prediction, target, beta=beta)`."""

from dataclasses import dataclass
from typing import Annotated

import torch
from torch import Tensor
from torch.nn import functional

from kairots.limits import Range, check
from kairots.metrics._mean import add, mean, merge


class SmoothL1:
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("loss", "metric")
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config:
        name: str = "SmoothL1"
        beta: Annotated[float, Range(low=0.0)] = 1.0

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or SmoothL1.Config()
        self.total: Tensor | None = None
        self.count: Tensor | None = None

    def _sum(self, *, prediction: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        scored = target.isfinite()
        losses = functional.smooth_l1_loss(
            prediction,
            torch.where(scored, target, prediction),
            reduction="none",
            beta=self.config.beta,
        )
        return torch.where(scored, losses, 0.0).sum(), scored.sum()

    def __call__(self, *, prediction: Tensor, target: Tensor) -> Tensor:
        total, count = self._sum(prediction=prediction, target=target)
        return total / count

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        total, count = self._sum(prediction=prediction.double(), target=target.double())
        add(metric=self, total=total, count=count)

    def merge(self, *, other: "SmoothL1") -> None:
        merge(metric=self, other=other)

    def compute(self) -> float:
        return mean(metric=self)
