"""Empirical correlation coefficient.

Error type: Correlation
Caveat: A biased forecast can still score 1.
Error source: https://arxiv.org/abs/2203.10716 Eq. 61

It is the Pearson correlation of each series' forecasts and targets, averaged over series.
The paper prints one sum over the product of both squared deviations, which is not a correlation; the standard form is used.
A series with constant forecasts or targets is left out; `PearsonR` pools every series instead.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.metrics._point import _Series


class CORR(_Series):
    GROUP = "Point forecast > Correlation"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "max"

    @dataclass(kw_only=True)
    class Config(_Series.Config):
        name: str = "CORR"

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        return (prediction, target, prediction**2, target**2, prediction * target)

    def compute(self) -> float:
        count, p, t, pp, tt, pt = self.series()
        spreads = torch.stack((pp - p * p / count, tt - t * t / count))
        # A constant series leaves rounding error, not an exact zero.
        varied = (spreads > 1e-12 * torch.stack((pp, tt))).all(0)
        if not varied.any():
            return float("nan")
        shared = pt - p * t / count
        return float((shared / spreads.prod(0).sqrt())[varied].mean().item())
