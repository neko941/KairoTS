"""Masked-update branch of `PartialTraining`: every client runs the full model forward and trains only some parameter groups.

A group is one module's own parameters, in `named_parameters` order.
A frozen group gets no gradient, so the optimizer skips it.
Clients upload only the parameters they trained.

Leaves decide which groups each client trains in `trainable(*, client_id, groups)`.
For within-parameter masks, the client zeros unselected positions and masks their gradients.
The server can receive only the selected values through the compact uplink."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor

from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.PartialTraining import PartialTraining


class Masked(PartialTraining):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Client(PartialTraining.Client):
        client_id: int
        trainable: Callable[..., list[str]] | None = None
        trained: list[str] = field(default_factory=list)
        positions: dict[str, tuple[Tensor, ...]] = field(default_factory=dict)

        def fit(self, *, model: Any, **arguments: Any) -> float:
            """Freeze every group outside `trainable(client_id, groups)`, then fit.

            A frozen parameter gets no gradient, so the optimizer skips it."""
            groups = list(
                dict.fromkeys(
                    name.rpartition(".")[0] for name, _ in model.named_parameters()
                )
            )
            chosen = set(
                groups
                if self.trainable is None
                else self.trainable(client_id=self.client_id, groups=groups)
            )
            handles = []
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.rpartition(".")[0] in chosen)
                if parameter.requires_grad:
                    self.trained.append(name)
                    if name in self.positions:
                        where = tuple(
                            axis.to(parameter.device) for axis in self.positions[name]
                        )
                        with torch.no_grad():
                            parameter.copy_(Masked.masked(value=parameter, where=where))
                        handles.append(
                            parameter.register_hook(
                                lambda gradient, where=where: Masked.masked(
                                    value=gradient, where=where
                                )
                            )
                        )
            try:
                return super().fit(model=model, **arguments)
            finally:
                for handle in handles:
                    handle.remove()

    @staticmethod
    def masked(*, value: Tensor, where: tuple[Tensor, ...]) -> Tensor:
        masked = torch.zeros_like(value)
        masked[where] = value[where]
        return masked

    @staticmethod
    def pack(
        *, tensors: dict[str, Tensor], positions: dict[str, tuple[Tensor, ...]]
    ) -> dict[str, Tensor]:
        return {
            name: tensor[positions[name]] if name in positions else tensor
            for name, tensor in tensors.items()
        }

    def trainable(self, *, client_id: int, groups: list[str]) -> list[str]:
        raise NotImplementedError

    def client_update(self, *, worker: Any, job: Job) -> Result:
        client = self.Client(client_id=job.client_id, trainable=self.trainable)
        result: Result = worker.update(job=job, client=client)
        uplink = result.uplink
        return replace(
            result,
            uplink=Message(
                sender=uplink.sender,
                receiver=uplink.receiver,
                tensors={
                    name: value
                    for name, value in uplink.tensors.items()
                    if name in client.trained
                },
            ),
        )
