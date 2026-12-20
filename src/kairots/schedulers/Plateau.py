"""Reduce the learning rate when the client's training loss stops falling (torch `ReduceLROnPlateau`).

It steps once per client update with that update's mean training loss.
After `patience` updates without a relative improvement of `threshold`, every rate is multiplied by `factor`.
The defaults are torch's."""

from dataclasses import dataclass
from typing import Annotated

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau

from kairots.limits import Range, check


@dataclass(kw_only=True)
class Plateau:
    # The worker passes the update's training loss to `step`.
    STEPS_ON_LOSS = True

    @dataclass(kw_only=True)
    class Config:
        name: str = "Plateau"
        factor: Annotated[
            float, Range(low=0, low_open=True, high=1, high_open=True)
        ] = 0.1
        patience: Annotated[int, Range(low=0)] = 10
        threshold: float = 1e-4

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> ReduceLROnPlateau:
        return ReduceLROnPlateau(
            optimizer,
            factor=self.config.factor,
            patience=self.config.patience,
            threshold=self.config.threshold,
        )
