"""Closed-form least-squares forecasting shared by OLS and OLSIN.

`ridge` adds a Ridge penalty; 0 is unpenalized least squares (minimum norm when rank deficient).
The intercept is never penalized: the windows are centered first, as scikit-learn does.
`individual` fits one model per channel; otherwise every channel's windows share one model.
`max_train_samples` keeps a random subset of the training rows, drawn from the run's seeded torch generator.

`fit` solves in float64 by an incremental QR over row blocks, so the rows never sit in memory twice; it is the same minimizer as an SVD solver."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from kairots.models.base import Model

# Rows per QR block.
CHUNK = 65536


class LeastSquares(Model):
    """Closed-form linear forecaster; subclasses choose the window features."""

    GROUP = "Linear"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "Centralized")
    REQUIRES = {"learner.name": ("Estimator",)}
    weight: Tensor
    bias: Tensor

    @dataclass(kw_only=True)
    class Config:
        name: str = "LeastSquares"
        head: str = "Forecasting"
        input_length: int = 720
        output_length: int = 96
        input_channels: int = 7
        ridge: float = 0.0
        individual: bool = False
        # 0 keeps every training row.
        max_train_samples: int = 0

        def __post_init__(self) -> None:
            if min(self.input_length, self.output_length, self.input_channels) < 1:
                raise ValueError("OLS lengths and channels must be positive")
            if self.ridge < 0 or self.max_train_samples < 0:
                raise ValueError("OLS ridge and max_train_samples must be nonnegative")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        models = config.input_channels if config.individual else 1
        features = config.input_length + self._extra_features()
        self.register_buffer(
            "weight",
            torch.zeros(models, features, config.output_length, dtype=torch.float64),
        )
        self.register_buffer(
            "bias", torch.zeros(models, config.output_length, dtype=torch.float64)
        )

    def _extra_features(self) -> int:
        """Features beyond the window steps."""
        return 0

    def _intercept(self) -> bool:
        return True

    def _features(self, *, windows: Tensor) -> tuple[Tensor, Tensor]:
        """Features and the level to add back, for windows [..., input_length]."""
        return windows, torch.zeros_like(windows[..., :1])

    def fit(self, *, batch_x: Tensor, batch_y: Tensor) -> float:
        """Solve every model on these windows; returns the training MSE."""
        return self.fit_batches(batches=((batch_x, batch_y),))

    def fit_batches(self, *, batches: Any) -> float:
        """`fit` on batches of windows, read twice: once to count them, once to gather the kept rows.
        A row is one channel of one window; only the rows a model keeps are held, in float64."""
        config = self.config
        count = 0
        for batch_x, batch_y in batches:
            if batch_x.shape[0] == 0 or batch_x.shape[0] != batch_y.shape[0]:
                raise ValueError("OLS requires aligned, nonempty batches")
            if batch_x.shape[1:] != (config.input_length, config.input_channels):
                raise ValueError("OLS input windows do not match its configured shape")
            if batch_y.shape[1:] != (config.output_length, config.input_channels):
                raise ValueError("OLS futures do not match its configured shape")
            count += batch_x.shape[0]
        if count == 0:
            raise ValueError("OLS requires aligned, nonempty batches")
        # Row r of a shared model is window r % count of channel r // count.
        models = config.input_channels if config.individual else 1
        rows = count if config.individual else count * config.input_channels
        indices = []
        for _ in range(models):
            if config.max_train_samples and rows > config.max_train_samples:
                indices.append(torch.randperm(rows)[: config.max_train_samples])
            else:
                indices.append(torch.arange(rows))
        groups = [
            (
                torch.empty(len(index), config.input_length, dtype=torch.float64),
                torch.empty(len(index), config.output_length, dtype=torch.float64),
            )
            for index in indices
        ]
        first = 0
        for batch_x, batch_y in batches:
            batch_x, batch_y = batch_x.cpu(), batch_y.cpu()
            last = first + batch_x.shape[0]
            for model, (index, (context, future)) in enumerate(
                zip(indices, groups, strict=True)
            ):
                window = index % count
                (positions,) = torch.nonzero(
                    (window >= first) & (window < last), as_tuple=True
                )
                taken = window[positions] - first
                channel = (
                    torch.full_like(taken, model)
                    if config.individual
                    else index[positions] // count
                )
                context[positions] = batch_x[taken, :, channel].to(torch.float64)
                future[positions] = batch_y[taken, :, channel].to(torch.float64)
            first = last
        intercept = self._intercept()
        error, count = 0.0, 0
        for index, (context, future) in enumerate(groups):
            features, level = self._features(windows=context)
            target = future - level
            weight, bias = _solve(
                features=features,
                target=target,
                ridge=config.ridge,
                intercept=intercept,
            )
            self.weight[index] = weight
            self.bias[index] = bias
            error += float(((features @ weight + bias - target) ** 2).sum())
            count += target.numel()
        return error / count

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        # [batch, channels, steps]
        windows = batch_x.transpose(1, 2).to(torch.float64)
        features, level = self._features(windows=windows)
        if self.config.individual:
            output = torch.einsum("bcf,cft->bct", features, self.weight) + self.bias
        else:
            output = features @ self.weight[0] + self.bias[0]
        return (output + level).transpose(1, 2).to(batch_x.dtype)


def _solve(
    *, features: Tensor, target: Tensor, ridge: float, intercept: bool
) -> tuple[Tensor, Tensor]:
    """Least squares (Ridge when ridge > 0) weights [features, steps] and bias [steps].

    With an intercept the rows are centered first, so the intercept is unpenalized, as scikit-learn fits it.
    Row blocks fold into one triangular factor (incremental QR); the Ridge penalty is `sqrt(ridge) I` as extra rows."""
    width = features.shape[1]
    feature_mean = features.mean(dim=0) if intercept else features.new_zeros(width)
    target_mean = target.mean(dim=0) if intercept else target.new_zeros(target.shape[1])
    factor = features.new_zeros(0, width)
    projected = target.new_zeros(0, target.shape[1])
    blocks = [
        (features[s : s + CHUNK] - feature_mean, target[s : s + CHUNK] - target_mean)
        for s in range(0, features.shape[0], CHUNK)
    ]
    if ridge > 0:
        blocks.append(
            (
                torch.eye(width, dtype=features.dtype) * ridge**0.5,
                target.new_zeros(width, target.shape[1]),
            )
        )
    for rows, values in blocks:
        q, factor = torch.linalg.qr(torch.cat([factor, rows]))
        projected = q.T @ torch.cat([projected, values])
    # gelsd: the minimum-norm solution when the factor is singular.
    weight = torch.linalg.lstsq(factor, projected, driver="gelsd").solution
    return weight, target_mean - feature_mean @ weight
