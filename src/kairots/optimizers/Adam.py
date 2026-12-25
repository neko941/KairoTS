"""Scale optimization steps by exponential estimates of the gradient moments.

Title: Adam: A Method for Stochastic Optimization
Authors: Kingma and Ba
Venue: International Conference on Learning Representations, 2015
DOI: none
Preprint: arXiv:1412.6980v9
Code: none
ID: 2773700
Family: Optimizer
Tasks: Optimization

`betas` defaults to the paper's (0.9, 0.999); a port sets it when its source trains with others.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Any

from torch import Tensor
from torch.optim import Adam as TorchAdam
from torch.optim import Optimizer

from kairots.limits import Range, check
from kairots.optimizers.base import Optimizer as OptimizerSettings


class Adam:
    @dataclass(kw_only=True)
    class Config(OptimizerSettings.Config):
        name: str = "Adam"
        betas: tuple[float, float] = (0.9, 0.999)
        # Added to the root of the second moment.
        epsilon: Annotated[float, Range(low=0, low_open=True)] = 1e-8

        def __post_init__(self) -> None:
            check(self)
            if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
                raise ValueError("Adam betas are two values in [0, 1)")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def build(
        self, *, parameters: Iterable[Tensor], learning_rate: float, fused: bool
    ) -> Optimizer:
        options: dict[str, Any] = {
            "lr": learning_rate,
            "betas": tuple(self.config.betas),
            "eps": self.config.epsilon,
            "weight_decay": self.config.weight_decay,
        }
        if fused and "fused" in TorchAdam.__init__.__code__.co_varnames:
            options["fused"] = True
        return TorchAdam(parameters, **options)
