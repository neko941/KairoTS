"""Closed-form least-squares forecasting shared by OLS and OLSIN.

`ridge` adds a Ridge penalty; 0 is unpenalized least squares (minimum norm when rank deficient).
The intercept is never penalized: the windows are centered first, as scikit-learn does.
`individual` fits one model per channel; otherwise every channel's windows share one model.
`max_train_samples` keeps a random subset of the training rows, drawn from the run's seeded torch generator.

`fit` solves in float64 by an incremental QR over row blocks, so the rows never sit in memory twice; it is the same minimizer as an SVD solver."""

from dataclasses import dataclass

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
        config = self.config
        if batch_x.shape[0] == 0 or batch_x.shape[0] != batch_y.shape[0]:
            raise ValueError("OLS requires aligned, nonempty batches")
        if batch_x.shape[1:] != (config.input_length, config.input_channels):
            raise ValueError("OLS input windows do not match its configured shape")
        if batch_y.shape[1:] != (config.output_length, config.input_channels):
            raise ValueError("OLS futures do not match its configured shape")
        # [channels, windows, steps]
        contexts = batch_x.permute(2, 0, 1).to(torch.float64)
        futures = batch_y.permute(2, 0, 1).to(torch.float64)
        groups = (
            [(contexts[c], futures[c]) for c in range(config.input_channels)]
            if config.individual
            else [
                (
                    contexts.reshape(-1, contexts.shape[-1]),
                    futures.reshape(-1, futures.shape[-1]),
                )
            ]
        )
        intercept = self._intercept()
        error, count = 0.0, 0
        for index, (context, future) in enumerate(groups):
            if config.max_train_samples and context.shape[0] > config.max_train_samples:
                keep = torch.randperm(context.shape[0])[: config.max_train_samples]
                context, future = context[keep], future[keep]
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
