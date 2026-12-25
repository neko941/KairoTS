"""Median absolute scaled error.

Error type: Scaled
Symmetry: Symmetric; over- and under-forecasts count the same.
Caveat: Below 1 beats the in-sample naive benchmark. Long horizons over a one-step benchmark give values far above 1.
Error source: https://arxiv.org/abs/2203.10716 Eq. 48

It is the median where `MASE` takes the mean: each absolute error over the history's mean absolute seasonal difference.
A zero scale counts as 1.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Median


class MdASE(_Median):
    GROUP = "Point forecast > Scaled"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "seasonal_scale")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Median.Config):
        name: str = "MdASE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        seasonal_scale: Tensor,
        **context: Tensor,
    ) -> Tensor:
        return (prediction - target).abs() / seasonal_scale.where(
            seasonal_scale != 0, 1.0
        )
