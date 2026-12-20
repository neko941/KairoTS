"""Halve the learning rate per client update, checked every `interval` updates.

This is TSLib's `lradj="type1"`, as its classification experiments call it.
After every `interval`-th client update `n`, the rate becomes `learning_rate * 0.5 ** (n - 1)`.
It stays there until the next multiple of `interval`.
So with `interval` 5 the cuts are 2**-4 after update 5 and 2**-9 after update 10.
With `interval` 1 it halves every update.
Torch `StepLR` differs: it multiplies by a constant gamma every `step_size` epochs.
The rate is read back from the optimizer.
So a client update that resumes from a saved optimizer and scheduler state continues."""

from dataclasses import dataclass
from typing import Annotated

from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from kairots.limits import Range, check


@dataclass(kw_only=True)
class Halving:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Halving"
        interval: Annotated[int, Range(low=1)] = 5

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> LRScheduler:
        return _Halving(optimizer, interval=self.config.interval)


class _Halving(LRScheduler):
    def __init__(  # positional: torch LRScheduler signature.
        self, optimizer: Optimizer, *, interval: int
    ) -> None:
        self.interval = interval
        super().__init__(optimizer)

    def get_lr(self) -> list[float | Tensor]:
        if self.last_epoch == 0 or self.last_epoch % self.interval:
            return [group["lr"] for group in self.optimizer.param_groups]
        return [base * 0.5 ** (self.last_epoch - 1) for base in self.base_lrs]
