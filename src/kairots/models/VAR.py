"""Forecast the next step as a linear function of the last lags of every channel.

Title: Private Federated Learning for High-dimensional Time Series
Authors: Chen and Zhu
Venue: preprint
DOI: none
Preprint: arXiv:2604.07135v2
Code: https://github.com/CKKQ/FL-VAR/tree/ba8490523909b641fad9433e21cc410e91fa7f1c
ID: 7884
Family: Model > Linear > Regression
Tasks: Forecasting

The coefficients are the sum of a low-rank `common` part and a sparse `deviation`; `input_length` is the lag order.
Each series is centered by its training mean, and there is no other intercept.
`FedVAR` shares `common` between clients; without it, `estimator` fits one client's series alone:

- `low_rank_sparse`: both parts, with a nuclear-norm and an L1 penalty.
- `low_rank`, `sparse`: one part only; the penalty is chosen from six values on the last 10% of the rows, at least 12.
- `least_squares`: no penalty.

For `low_rank_sparse`, empty penalty grids are spread around the root mean square of the least-squares coefficients.
The best pair has the lowest BIC, or the lowest error on the last `validation_fraction` of the rows.
The two parts are told apart by a bound, `bound_multiples` times three root mean squares.
The authors' code clips the entries of `common` to it (`bound_on="common"`).
The paper bounds the largest singular value of `deviation` instead (`"deviation"`); it gives no tolerances for that form, so the code's are used.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import torch
from torch import Tensor

from kairots.layers.VectorAutoregression import (
    bic,
    fit_low_rank_sparse,
    fit_penalized,
    least_squares,
    ratio_rank,
    regression_rows,
    series_mean,
    shrink_singular_values,
    soft_threshold,
)
from kairots.limits import Range, check
from kairots.models.base import Model


class VAR(Model):
    GROUP = "Linear > Regression"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "FedVAR")
    REQUIRES = {"learner.name": ("Estimator", "Stateless")}
    common: Tensor
    deviation: Tensor
    mean: Tensor

    @staticmethod
    def validate(*, experiment: Any) -> None:
        if not getattr(experiment.learner, "chronological", True):
            raise ValueError(
                "VAR validates on the last rows; set learner.chronological true"
            )

    @dataclass(kw_only=True)
    class Config:
        name: str = "VAR"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 4
        output_length: Annotated[int, Range(low=1, high=1)] = 1
        input_channels: Annotated[int, Range(low=1)] = 7
        estimator: Literal["low_rank_sparse", "low_rank", "sparse", "least_squares"] = (
            "low_rank_sparse"
        )
        selection: Literal["bic", "validation"] = "bic"
        validation_fraction: Annotated[
            float, Range(low=0, high=0.5, low_open=True, high_open=True)
        ] = 0.2
        # Empty: 8 values each, from 0.01 to 10 and from 0.001 to 1 root mean squares.
        low_rank_penalties: tuple[float, ...] = ()
        sparse_penalties: tuple[float, ...] = ()
        bound_on: Literal["common", "deviation"] = "common"
        bound_multiples: tuple[float, ...] = (1.0,)
        max_iterations: Annotated[int, Range(low=1)] = 3000
        # The rank rule compares this many singular values and adds
        # `rank_ridge` * sqrt(coefficients per channel / rows) to each.
        max_rank: Annotated[int, Range(low=2)] = 6
        rank_ridge: Annotated[float, Range(low=0, low_open=True)] = 0.01

        def __post_init__(self) -> None:
            check(self)
            if not self.bound_multiples or min(self.bound_multiples) <= 0:
                raise ValueError("bound_multiples needs positive values")
            if min((*self.low_rank_penalties, *self.sparse_penalties, 0.0)) < 0:
                raise ValueError("penalties must be >= 0")

    config: Config

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        channels = config.input_channels
        shape = (config.input_length * channels, channels)
        self.register_buffer("common", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("deviation", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(channels, dtype=torch.float64))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        rows = (batch_x - self.mean).flip(1).flatten(1)
        output = rows @ (self.common + self.deviation) + self.mean
        return output[:, None].to(batch_x.dtype)

    def fit(self, *, batch_x: Tensor, batch_y: Tensor) -> float:
        """Fit both parts to all windows, in time order; return the mean squared error."""
        mean = series_mean(batch_x=batch_x, batch_y=batch_y)
        rows, steps = regression_rows(batch_x=batch_x - mean, batch_y=batch_y - mean)
        empty = torch.zeros_like(self.common, device="cpu")
        match self.config.estimator:
            case "low_rank_sparse":
                common, deviation = self.decompose(rows=rows, steps=steps)
            case "low_rank":
                common, deviation = self.penalized(rows=rows, steps=steps), empty
            case "sparse":
                common, deviation = empty, self.penalized(rows=rows, steps=steps)
            case _:
                common, deviation = empty, least_squares(rows=rows, steps=steps)
        self.common.copy_(common)
        self.deviation.copy_(deviation)
        self.mean.copy_(mean)
        return (steps - rows @ (common + deviation)).square().mean().item()

    def rank(self, *, common: Tensor, count: int) -> int:
        """Rank of `common`, from the ratios of its singular values; `count` rows were fitted."""
        ridge = self.config.rank_ridge * (len(common) / count) ** 0.5 + 1e-12
        return ratio_rank(common=common, ridge=ridge, max_rank=self.config.max_rank)

    def decompose(self, *, rows: Tensor, steps: Tensor) -> tuple[Tensor, Tensor]:
        """(common, deviation) with the best penalties and bound of the grids."""
        config = self.config
        scale = least_squares(rows=rows, steps=steps).square().mean().sqrt().item()
        low_rank = config.low_rank_penalties or grid(scale=scale, low=-2, high=1)
        sparse = config.sparse_penalties or grid(scale=scale, low=-3, high=0)
        held = 0
        if config.selection == "validation":
            held = max(1, int(len(rows) * config.validation_fraction + 0.5))
        kept = len(rows) - held
        best = (float("inf"), torch.empty(0), torch.empty(0))
        for multiple in config.bound_multiples:
            for low_rank_penalty in low_rank:
                for sparse_penalty in sparse:
                    full, common, deviation = fit_low_rank_sparse(
                        rows=rows[:kept],
                        steps=steps[:kept],
                        low_rank_penalty=low_rank_penalty,
                        sparse_penalty=sparse_penalty,
                        bound=3 * multiple * scale + 1e-12,
                        bound_on=config.bound_on,
                        max_iterations=config.max_iterations,
                    )
                    if held:
                        score = (steps[kept:] - rows[kept:] @ full).square().mean()
                        score = score.item()
                    else:
                        rank = self.rank(common=common, count=kept)
                        freedom = rank * (sum(common.shape) - rank)
                        freedom += int((deviation.abs() > 1e-8).sum())
                        score = bic(
                            rows=rows, steps=steps, weights=full, freedom=freedom
                        )
                    if score < best[0]:
                        best = (score, common, deviation)
        if not len(best[1]):
            raise ValueError("no penalty pair gave a finite score")
        return best[1:]

    def penalized(self, *, rows: Tensor, steps: Tensor) -> Tensor:
        """Coefficients with one penalty, the best of its grid on the last rows."""
        low_rank = self.config.estimator == "low_rank"
        held = 0 if len(rows) <= 24 else max(12, int(0.1 * len(rows) + 0.5))
        kept = len(rows) - held
        moment = rows[:kept].T @ steps[:kept]
        penalties = (
            self.config.low_rank_penalties if low_rank else self.config.sparse_penalties
        )
        if not penalties:
            largest = (
                torch.linalg.matrix_norm(moment, ord=2)
                if low_rank
                else moment.abs().max()
            )
            exponents = torch.linspace(-3, 0, 6, dtype=torch.float64)
            penalties = (max(largest.item(), 1e-12) * 10**exponents).tolist()
        best = (float("inf"), moment)
        for penalty in penalties:
            weights = fit_penalized(
                rows=rows[:kept],
                steps=steps[:kept],
                penalty=penalty,
                shrink=shrink_singular_values if low_rank else soft_threshold,
            )
            first = kept if held else 0
            score = (steps[first:] - rows[first:] @ weights).square().mean().item()
            if score < best[0]:
                best = (score, weights)
        return best[1]


def grid(*, scale: float, low: int, high: int) -> list[float]:
    """Eight values from `scale` * 10^low to `scale` * 10^high."""
    return (scale * 10 ** torch.linspace(low, high, 8, dtype=torch.float64)).tolist()
