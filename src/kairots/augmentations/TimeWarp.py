"""Warp sample time coordinates using a smooth positive speed curve."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as nn_functional

from kairots.augmentations._common import randn, sample_positions


@dataclass(kw_only=True)
class TimeWarp:
    GROUP = "Time axis"

    @dataclass(kw_only=True)
    class Config:
        name: str = "TimeWarp"
        sigma: float = 0.2
        knots: int = 4

    def __init__(self, *, config: Config) -> None:
        if config.sigma < 0 or config.knots < 2:
            raise ValueError("TimeWarp needs nonnegative sigma and two knots")
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        speeds = 1 + self.config.sigma * randn(
            shape=(batch_x.shape[0], 1, self.config.knots),
            batch_x=batch_x,
            generator=generator,
        )
        speeds = (
            nn_functional.interpolate(
                speeds, size=batch_x.shape[1], mode="linear", align_corners=True
            )
            .squeeze(1)
            .clamp_min(0.05)
        )
        positions = speeds.cumsum(dim=1) - speeds[:, :1]
        positions = positions / positions[:, -1:] * (batch_x.shape[1] - 1)
        return sample_positions(values=batch_x, positions=positions)
