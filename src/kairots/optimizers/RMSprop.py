"""Divide each gradient by a running average of its recent magnitude.

Title: Neural Networks for Machine Learning, Lecture 6e: RMSProp
Authors: Tieleman and Hinton
Venue: Coursera, 2012
DOI: none
Preprint: none
Code: none
ID: none
Family: Optimizer
Tasks: Optimization

`decay` defaults to PyTorch's 0.99; the lecture and Keras use 0.9.
Keras also uses an `epsilon` of 1e-7.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated

from torch import Tensor
from torch.optim import Optimizer
from torch.optim import RMSprop as TorchRMSprop

from kairots.limits import Range, check
from kairots.optimizers.base import Optimizer as OptimizerSettings


class RMSprop:
    @dataclass(kw_only=True)
    class Config(OptimizerSettings.Config):
        name: str = "RMSprop"
        decay: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.99
        epsilon: Annotated[float, Range(low=0.0)] = 1e-8
        momentum: Annotated[float, Range(low=0.0)] = 0.0

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(
        self, *, parameters: Iterable[Tensor], learning_rate: float, fused: bool
    ) -> Optimizer:
        # PyTorch has no fused RMSprop.
        # positional: the torch.optim learning-rate argument
        return TorchRMSprop(
            parameters,
            learning_rate,
            alpha=self.config.decay,
            eps=self.config.epsilon,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
        )
