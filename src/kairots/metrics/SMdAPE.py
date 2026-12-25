"""Symmetric median absolute percentage error.

Error type: Percentage
Symmetry: Asymmetric despite its name; underestimates cost more, so it can favour slight over-forecasts.
Caveat: Needs a meaningful zero.
Error source: https://arxiv.org/abs/2203.10716 Eq. 21

It is the median of `200 * |prediction - target| / (|target| + |prediction|)`.
A zero denominator counts as 1, as in `SMAPE`.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Median


class SMdAPE(_Median):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Median.Config):
        name: str = "SMdAPE"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        size = target.abs() + prediction.abs()
        return 200 * (prediction - target).abs() / size.where(size > 0, 1.0)
