"""Mergeable Pearson correlation, averaged over channels.

Sums are kept per channel in float64, so merging clients stays exact.
Non-finite targets are left out per channel, as in `R2`.
A scored channel with a constant target or a constant prediction has no defined correlation and makes the aggregate NaN, never a silent zero.
Test-only: Pearson R is for reporting and never drives model selection."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class PearsonR:
    GROUP = "Point forecast > Correlation"
    ROLES = ("metric",)
    TASKS = ("Forecasting", "Imputation", "MaskedImputation")
    NEEDS = ("point_prediction", "target")
    DIRECTION = "max"
    PHASES = ("test",)

    # Per channel: count, prediction sum, target sum, squared sums, cross sum.
    sums: Tensor | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "PearsonR"

    def __init__(self, *, config: Config | None = None) -> None:
        self.sums = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        target = target.double().flatten(end_dim=-2)
        prediction = prediction.double().flatten(end_dim=-2)
        scored = target.isfinite()
        target = target.where(scored, 0.0)
        prediction = prediction.where(scored, 0.0)
        value = torch.stack(
            [
                scored.sum(dim=0).double(),
                prediction.sum(dim=0),
                target.sum(dim=0),
                (prediction**2).sum(dim=0),
                (target**2).sum(dim=0),
                (prediction * target).sum(dim=0),
            ]
        )
        self.sums = value if self.sums is None else self.sums + value

    def merge(self, *, other: "PearsonR") -> None:
        if other.sums is not None:
            self.sums = other.sums if self.sums is None else self.sums + other.sums

    def compute(self) -> float:
        if self.sums is None or not self.sums[0].any():
            raise ValueError("PearsonR has no observations")
        count, prediction_sum, target_sum, prediction_squares, target_squares, cross = (
            self.sums
        )
        scored = count > 0
        count = count[scored]
        covariance = cross[scored] - prediction_sum[scored] * target_sum[scored] / count
        prediction_spread = (
            prediction_squares[scored] - prediction_sum[scored] ** 2 / count
        )
        target_spread = target_squares[scored] - target_sum[scored] ** 2 / count
        # A constant series leaves rounding error, not an exact zero.
        constant = (prediction_spread <= 1e-12 * prediction_squares[scored]) | (
            target_spread <= 1e-12 * target_squares[scored]
        )
        if constant.any():
            return float("nan")
        return float(
            (covariance / (prediction_spread * target_spread).sqrt()).mean().item()
        )
