"""Keep the learning rate, lower it by `factor`, then anneal it along a cosine that never reaches zero.

This is xLSTM-Mixer's schedule (`cli_helper.py` of its official code), one step per client update.
Client updates count from 1, so the first phase lasts `start_iterations - 1` updates:

- Below `start_iterations` the rate is `learning_rate`; the official code calls this its warmup, but nothing rises.
- For the next `hold_iterations` updates it is `learning_rate * factor`.
- After that it is `learning_rate * factor * (1 + cos(pi * k / decay_iterations)) / 2` for k = 0, 1, ...
  k stops at `decay_iterations - 1`, and the rate stays there."""

import math
from dataclasses import dataclass
from typing import Annotated

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from kairots.limits import Range, check


@dataclass(kw_only=True)
class HoldCosine:
    @dataclass(kw_only=True)
    class Config:
        name: str = "HoldCosine"
        start_iterations: Annotated[int, Range(low=0)] = 5
        hold_iterations: Annotated[int, Range(low=0)] = 2
        decay_iterations: Annotated[int, Range(low=1)] = 15
        factor: Annotated[float, Range(low=0.0, low_open=True)] = 0.98

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(self, *, optimizer: Optimizer, iterations: int) -> LRScheduler:
        return LambdaLR(optimizer, lambda step: self._scale(update=step + 1))

    def _scale(self, *, update: int) -> float:
        config = self.config
        if update < config.start_iterations:
            return 1.0
        k = max(update - config.start_iterations - config.hold_iterations, 0)
        k = min(k, config.decay_iterations - 1)
        return config.factor * (1 + math.cos(math.pi * k / config.decay_iterations)) / 2
