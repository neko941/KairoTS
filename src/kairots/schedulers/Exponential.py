"""Multiply the learning rate by `factor` after every client update (torch `ExponentialLR`).

After update `n` the rate is `learning_rate * factor ** max(0, n - hold)`.
`hold` 3 with `factor` 0.9 is the `lradj="type3"` schedule of PatchTST's official code."""

from dataclasses import dataclass

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ExponentialLR, LambdaLR, LRScheduler


class Exponential:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Exponential"
        factor: float = 0.9
        # Updates before the rate starts to fall.
        hold: int = 0

        def __post_init__(self) -> None:
            if not 0 < self.factor <= 1:
                raise ValueError("Exponential factor must lie in (0, 1]")
            if self.hold < 0:
                raise ValueError("Exponential hold must be nonnegative")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> LRScheduler:
        factor, hold = self.config.factor, self.config.hold
        if hold == 0:
            return ExponentialLR(optimizer, gamma=factor)
        return LambdaLR(optimizer, lambda update: factor ** max(0, update - hold))
