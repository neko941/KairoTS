"""Scaled mean squared error.

Error type: Percentage
Caveat: Needs a history whose mean is stable and far from zero, so not a series with a trend.
Error source: https://arxiv.org/abs/2203.10716 Eq. 31

It is the mean squared error after dividing each error by the mean of the history.
The history is every value before the window's target, as for `MASE`.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class SMSE(_Mean):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "history_mean")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "SMSE"

    def terms(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        history_mean: Tensor,
        **context: Tensor,
    ) -> Tensor:
        return ((target - prediction) / history_mean) ** 2
