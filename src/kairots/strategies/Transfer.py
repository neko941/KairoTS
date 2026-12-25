"""Fine-tune a pretrained model separately for each target client.

Title: FedHealth: A Federated Transfer Learning Framework for Wearable Healthcare
Authors: Chen et al.
Venue: IEEE Intelligent Systems, 2020
DOI: 10.1109/MIS.2020.2988604
Preprint: arXiv:1907.09173
Code: none
ID: 7621
Family: NonFederated > LocalOnly
Tasks: Classification

Each target client uses its own data, following FedHealth.
See Chen et al., "FedHealth: A Federated Transfer Learning Framework for Wearable Healthcare".
It appeared in IEEE Intelligent Systems in 2020.

Start from the source run with `initialization.name = "Pretrained"`.
The split's `train_windows` sets the few-shot budget, using the last windows before the cut.
Each target client trains alone and keeps its model, as in `LocalOnly`.
Parameters matching a `frozen` pattern stay at their pretrained values.
FedHealth's CORAL alignment of source and target features is not implemented.
"""

from dataclasses import dataclass, field
from fnmatch import fnmatch
from typing import Any

from torch import Tensor

from kairots.strategies.base import Strategy
from kairots.strategies.LocalOnly import LocalOnly


class Transfer(LocalOnly):
    GROUP = "Transfer"

    @dataclass(kw_only=True)
    class Config(LocalOnly.Config):
        name: str = "Transfer"
        # fnmatch patterns of parameter names kept at their pretrained values.
        frozen: tuple[str, ...] = ()

    @dataclass(kw_only=True)
    class Client(Strategy.Client):
        frozen: tuple[str, ...] = field(default_factory=tuple)

        def fit(
            self,
            *,
            learner: Any,
            model: Any,
            optimizer: Any,
            batches: Any,
            epochs: int,
            device: Any,
            loss_function: Any,
            reference_parameters: dict[str, Tensor],
        ) -> float:
            """Freeze matched parameters (no gradient, so the optimizer skips them)."""
            for name, parameter in model.named_parameters():
                # Never turn a gradient on: a model may freeze its own parts.
                if any(fnmatch(name, pattern) for pattern in self.frozen):
                    parameter.requires_grad_(False)
            return super().fit(
                learner=learner,
                model=model,
                optimizer=optimizer,
                batches=batches,
                epochs=epochs,
                device=device,
                loss_function=loss_function,
                reference_parameters=reference_parameters,
            )

    def __init__(self, *, config: Config) -> None:
        self.config: Transfer.Config = config

    def client_update(self, *, worker: Any, job: Any) -> Any:
        return worker.update(
            job=job, client=self.Client(frozen=tuple(self.config.frozen))
        )
