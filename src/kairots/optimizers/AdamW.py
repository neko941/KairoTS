"""Apply adaptive gradient updates with decoupled weight decay.

Title: Decoupled Weight Decay Regularization
Authors: Loshchilov and Hutter
Venue: International Conference on Learning Representations, 2019
DOI: none
Preprint: arXiv:1711.05101v3
Code: none
ID: 2357
Family: Optimizer
Tasks: Optimization
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from torch import Tensor
from torch.optim import AdamW as TorchAdamW
from torch.optim import Optimizer

from kairots.optimizers.base import Optimizer as OptimizerSettings


class AdamW:
    @dataclass(kw_only=True)
    class Config(OptimizerSettings.Config):
        name: str = "AdamW"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(
        self, *, parameters: Iterable[Tensor], learning_rate: float, fused: bool
    ) -> Optimizer:
        options: dict[str, Any] = {
            "lr": learning_rate,
            "weight_decay": self.config.weight_decay,
        }
        if fused and "fused" in TorchAdamW.__init__.__code__.co_varnames:
            options["fused"] = True
        return TorchAdamW(parameters, **options)
