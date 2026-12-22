"""Scale each sample and channel by a Gaussian factor."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class Scaling:
    GROUP = "Values"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Scaling"
        sigma: float = 0.1

    def __init__(self, *, config: Config) -> None:
        if config.sigma < 0:
            raise ValueError("Scaling sigma must be nonnegative")
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        factor = torch.randn(
            (batch_x.shape[0], 1, batch_x.shape[2]), generator=generator
        ).to(device=batch_x.device, dtype=batch_x.dtype)
        return batch_x * (1 + self.config.sigma * factor)
