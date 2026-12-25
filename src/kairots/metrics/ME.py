"""Mean error, the bias of a forecast.

Error type: Scale-dependent
Caveat: Only meaningful when every series has the same scale. Errors of opposite sign cancel.
Error source: https://arxiv.org/abs/2203.10716 Eq. 5

It is the mean of `target - prediction`: above 0 the model under-forecasts, below 0 it over-forecasts.
A non-finite target marks an unscored position."""

from dataclasses import dataclass

from torch import Tensor

from kairots.metrics._point import _Mean


class ME(_Mean):
    GROUP = "Point forecast > Scale-dependent"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "zero"
    PHASES = ("test",)

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "ME"

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        return target - prediction
