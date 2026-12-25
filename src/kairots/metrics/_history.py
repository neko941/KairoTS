"""What a metric reads from the series before a forecast: scales, means and the benchmark forecast."""

import torch
from torch import Tensor

from kairots.metrics.MASE import seasonal_scales

NAMES = (
    "seasonal_scale",
    "seasonal_squared_scale",
    "history_mean",
    "running_mean",
    "benchmark",
)


def history(
    *,
    names: set[str],
    series: Tensor,
    target_rows: list[int],
    output_length: int,
    offset_length: int,
    seasonality: int,
) -> dict[str, Tensor]:
    """The `names` among NAMES, one entry per window: (windows, channels), or (windows, horizon, channels) for the last two."""
    result = {}
    for name, power in (("seasonal_scale", 1), ("seasonal_squared_scale", 2)):
        if name in names:
            result[name] = seasonal_scales(
                series=series,
                target_rows=target_rows,
                seasonality=seasonality,
                power=power,
            )
    first = torch.tensor(target_rows, device=series.device)
    rows = first[:, None] + torch.arange(output_length, device=series.device)
    if names & {"history_mean", "running_mean"}:
        means = _means(series=series)
        if "history_mean" in names:
            result["history_mean"] = means[first]
        if "running_mean" in names:
            # The mean of every value up to and including the forecast row.
            result["running_mean"] = means[rows + 1]
    if "benchmark" in names:
        result["benchmark"] = seasonal_naive(
            series=series,
            rows=rows,
            origins=first - offset_length,
            seasonality=seasonality,
        )
    return result


def seasonal_naive(
    *, series: Tensor, rows: Tensor, origins: Tensor, seasonality: int
) -> Tensor:
    """The latest value of the same season seen before each window's origin; seasonality 1 is the naive forecast."""
    if len(origins) and int(origins.min()) < seasonality:
        raise ValueError("the benchmark forecast needs one season before each forecast")
    back = (rows - origins[:, None]) // seasonality + 1
    return series[rows - back * seasonality]


def _means(*, series: Tensor) -> Tensor:
    """Row t holds each channel's mean over the finite values of the first t rows."""
    seen = series.isfinite()
    start = series.new_zeros(1, series.shape[1], dtype=torch.float64)
    total = torch.cat((start, series.double().where(seen, 0.0).cumsum(0)))
    return total / torch.cat((start, seen.double().cumsum(0)))
