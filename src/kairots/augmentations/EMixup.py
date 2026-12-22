"""Mix time-series inputs and targets with beta-distributed weights and input noise.

Title: Enhanced mixup for improved time series analysis
Authors: Nguyen et al.
Venue: International Journal of Advances in Intelligent Informatics, 2025
DOI: 10.26555/ijain.v11i2.1592
Preprint: none
Code: none
ID: none
Family: Augmentation
Tasks: Classification

It uses the skewed Beta(40, 0.5) ratio, a vertical flip and the noise-generating module.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._mixup import (
    beta_sample,
    noise_module,
    paired_indices,
    vertical_flip,
)


@dataclass(kw_only=True)
class EMixup:
    GROUP = "Mixing"
    TASKS = ("Forecasting", "Classification")
    REQUIRES = {"learner.name": ("Gradient",)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "EMixup"
        vertical_flip_rate: float = 0.15
        noise_scale: float = 0.01

    def __init__(self, *, config: Config) -> None:
        if not 0 <= config.vertical_flip_rate <= 1 or config.noise_scale < 0:
            raise ValueError("EMixup flip rate must be in [0, 1] and noise nonnegative")
        self.config = config

    def apply_batch(
        self, *, batch_x: Tensor, batch_y: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if batch_x.ndim != 3 or batch_x.shape[0] != batch_y.shape[0]:
            raise ValueError("EMixup expects aligned [batch, time, channel] tensors")
        if torch.rand((), generator=generator).item() < self.config.vertical_flip_rate:
            batch_x = vertical_flip(batch_x=batch_x)
            if batch_y.is_floating_point():
                batch_y = vertical_flip(batch_x=batch_y)
        paired = paired_indices(batch_x=batch_x, generator=generator)
        paired_x = batch_x[paired]
        batch_x = noise_module(
            batch_x=batch_x, scale=self.config.noise_scale, generator=generator
        )
        paired_x = noise_module(
            batch_x=paired_x,
            scale=self.config.noise_scale,
            generator=generator,
        )
        mixing = beta_sample(alpha=40.0, beta=0.5, generator=generator).to(
            device=batch_x.device, dtype=batch_x.dtype
        )
        mixed = mixing * batch_x + (1 - mixing) * paired_x
        mixed = noise_module(
            batch_x=mixed, scale=self.config.noise_scale, generator=generator
        )
        return mixed, batch_y, batch_y[paired], mixing
