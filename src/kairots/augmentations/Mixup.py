"""Standard sample Mixup with target-weighted loss."""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._mixup import beta_sample, paired_indices


@dataclass(kw_only=True)
class Mixup:
    GROUP = "Mixing"
    TASKS = ("Forecasting", "Classification")
    REQUIRES = {"learner.name": ("Gradient",)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "Mixup"
        alpha: float = 0.5

    def __init__(self, *, config: Config) -> None:
        if config.alpha <= 0:
            raise ValueError("Mixup alpha must be positive")
        self.config = config

    def apply_batch(
        self, *, batch_x: Tensor, batch_y: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if batch_x.ndim != 3 or batch_x.shape[0] != batch_y.shape[0]:
            raise ValueError("Mixup expects aligned [batch, time, channel] tensors")
        mixing = beta_sample(
            alpha=self.config.alpha, beta=self.config.alpha, generator=generator
        ).to(device=batch_x.device, dtype=batch_x.dtype)
        paired = paired_indices(batch_x=batch_x, generator=generator)
        mixed = mixing * batch_x + (1 - mixing) * batch_x[paired]
        return mixed, batch_y, batch_y[paired], mixing
