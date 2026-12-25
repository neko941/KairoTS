"""Mergeable mean absolute scaled error follows TSLib `utils/m4_summary.py` `mase`.

Error type: Scaled
Symmetry: Symmetric; over- and under-forecasts count the same.
Optimal for: Median
Caveat: Below 1 beats the in-sample naive benchmark. Long horizons over a one-step benchmark give values far above 1, and scores with different benchmarks (naive or seasonal naive) do not compare.
Error source: https://arxiv.org/abs/2203.10716 Eqs. 46-47

It divides `|prediction - target|` by the mean absolute seasonal difference of the window's history.
The seasonal difference is `|h[t] - h[t - m]|`, where m is the seasonality.
It is computed per channel and pooled over scored positions.
A zero scale counts as 1.
A non-finite target marks an unscored position.

MASE is unchanged by a per-channel affine scaler, so scaled values give the raw-scale result.
`seasonal_scales` computes every window's scale from one cumulative sum over the client's series."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class MASE:
    GROUP = "Point forecast > Scaled"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target", "seasonal_scale")
    DIRECTION = "min"

    total: Tensor | None = None
    count: Tensor | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "MASE"

    def __init__(self, *, config: Config | None = None) -> None:
        self.total = None
        self.count = None

    def update(
        self,
        *,
        prediction: Tensor,
        target: Tensor,
        seasonal_scale: Tensor,
    ) -> None:
        """`seasonal_scale` holds each window's scale, (windows, channels)."""
        scale = torch.where(seasonal_scale == 0, 1.0, seasonal_scale).to(
            device=prediction.device
        )
        scored = target.isfinite()
        error = torch.where(scored, (prediction - target).abs(), 0.0)
        value = (error / scale[:, None, :]).sum()
        count = scored.sum()
        self.total = value if self.total is None else self.total + value
        self.count = count if self.count is None else self.count + count

    def merge(self, *, other: MASE) -> None:
        if other.total is not None:
            self.total = other.total if self.total is None else self.total + other.total
        if other.count is not None:
            self.count = other.count if self.count is None else self.count + other.count

    def compute(self) -> float:
        if self.total is None or self.count is None or not self.count:
            raise ValueError("MASE has no observations")
        return float((self.total / self.count).item())


def seasonal_scales(
    *, series: Tensor, target_rows: list[int], seasonality: int, power: int = 1
) -> Tensor:
    """(windows, channels): the mean of `|h[t] - h[t - m]| ** power` over the rows of `series` before each window's target."""
    if any(target <= seasonality for target in target_rows):
        raise ValueError("MASE history must be longer than seasonality")
    differences = (series[seasonality:] - series[:-seasonality]).abs().double() ** power
    # A missing value leaves its differences out of the mean.
    seen = differences.isfinite()
    start = differences.new_zeros(1, differences.shape[1])
    total = torch.cat((start, differences.where(seen, 0.0).cumsum(dim=0)))
    count = torch.cat((start, seen.double().cumsum(dim=0)))
    ends = torch.tensor(target_rows, device=series.device) - seasonality
    return (total[ends] / count[ends]).to(dtype=series.dtype)
