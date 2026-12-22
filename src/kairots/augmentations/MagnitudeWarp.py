"""Multiply each series by a smooth random magnitude curve."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as nn_functional

from kairots.augmentations._common import randn


@dataclass(kw_only=True)
class MagnitudeWarp:
    GROUP = "Values"

    @dataclass(kw_only=True)
    class Config:
        name: str = "MagnitudeWarp"
        sigma: float = 0.2
        knots: int = 4

    def __init__(self, *, config: Config) -> None:
        if config.sigma < 0 or config.knots < 2:
            raise ValueError("MagnitudeWarp needs nonnegative sigma and two knots")
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        knots = 1 + self.config.sigma * randn(
            shape=(batch_x.shape[0], self.config.knots, batch_x.shape[2]),
            batch_x=batch_x,
            generator=generator,
        )
        curve = nn_functional.interpolate(
            knots.transpose(1, 2),
            size=batch_x.shape[1],
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)
        return batch_x * curve
