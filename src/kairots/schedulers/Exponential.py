"""Multiply the learning rate by `factor` after every client update (torch `ExponentialLR`).

After update `n` the rate is `learning_rate * factor ** n`."""

from dataclasses import dataclass

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ExponentialLR


class Exponential:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Exponential"
        factor: float = 0.9

        def __post_init__(self) -> None:
            if not 0 < self.factor <= 1:
                raise ValueError("Exponential factor must lie in (0, 1]")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> ExponentialLR:
        return ExponentialLR(optimizer, gamma=self.config.factor)
