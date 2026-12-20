"""Decay the learning rate at fractions of the total update count."""

from dataclasses import dataclass
from typing import Annotated

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, MultiStepLR

from kairots.limits import Range, check


class MultiStep:
    @dataclass(kw_only=True)
    class Config:
        name: str = "MultiStep"
        fractions: tuple[float, ...] = (0.75, 0.9)
        factor: Annotated[
            float, Range(low=0, high=1, low_open=True, high_open=True)
        ] = 0.1

        def __post_init__(self) -> None:
            check(self)
            if not all((0 < value < 1 for value in self.fractions)):
                raise ValueError("MultiStep fractions and factor must lie in (0, 1)")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> LRScheduler:
        return MultiStepLR(
            optimizer,
            milestones=[
                max(1, int(iterations * value)) for value in self.config.fractions
            ],
            gamma=self.config.factor,
        )
