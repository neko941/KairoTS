"""Modified symmetric mean absolute percentage error.

Error type: Percentage
Symmetry: Asymmetric above the cut-off, as SMAPE is.
Caveat: The cut-off depends on the scale of the series, and the paper calls it ad hoc.
Error source: https://arxiv.org/abs/2203.10716 Eq. 22

It is `SMAPE` with the denominator `max(|target| + |prediction| + epsilon, 0.5 + epsilon)`, so small values do not blow it up.
A non-finite target marks an unscored position."""

from dataclasses import dataclass
from typing import Annotated

from torch import Tensor

from kairots.limits import Range, check
from kairots.metrics._point import _Mean


class MSMAPE(_Mean):
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config(_Mean.Config):
        name: str = "MSMAPE"
        epsilon: Annotated[float, Range(low=0)] = 0.1

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        size = target.abs() + prediction.abs()
        epsilon = self.config.epsilon
        return (
            200
            * (prediction - target).abs()
            / (size + epsilon).clamp(min=0.5 + epsilon)
        )
