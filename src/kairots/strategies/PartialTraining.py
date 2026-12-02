"""Partial-training branch of `Heterogeneous`: the server owns one model and splits it into parts that clients train.

Each client trains and uploads only its part; a part may be any set of elements of the global tensors.
The server averages each element, unweighted, over the round's clients holding it, and keeps the global value elsewhere.
`Heterogeneous` sends no sample count, so there is nothing to weight by.
`grid` says which global positions a client's tensor holds; the default is the whole tensor.

Two transports branch from it.
`Submodel` sends each client a physically smaller model cut from the global one.
`MaskedUpdate` sends the full model and masks the backward pass."""

import torch
from torch import Tensor

from kairots.runtime.contracts import Message
from kairots.strategies.Heterogeneous import Heterogeneous


class PartialTraining(Heterogeneous):
    ABSTRACT = True

    def grid(
        self, *, name: str, full: torch.Size, sub: torch.Size, client_id: int
    ) -> list[Tensor]:
        """Per axis, the global positions a client's tensor holds: the whole tensor here."""
        return [torch.arange(size) for size in full]

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Each element: the unweighted mean over the clients holding it, else its global value."""
        merged = {}
        for name, value in global_params.items():
            held = [
                (int(message.sender.split(":")[1]), message.tensors[name])
                for message in uplinks
                if name in message.tensors
            ]
            if not value.is_floating_point() or not held:
                merged[name] = value
                continue
            if value.ndim == 0:
                merged[name] = torch.stack([tensor for _, tensor in held]).mean()
                continue
            total = torch.zeros_like(value)
            count = torch.zeros_like(value)
            for client_id, tensor in held:
                where = torch.meshgrid(
                    *self.grid(
                        name=name,
                        full=value.shape,
                        sub=tensor.shape,
                        client_id=client_id,
                    ),
                    indexing="ij",
                )
                total.index_put_(where, tensor.to(value.dtype), accumulate=True)
                count.index_put_(where, torch.ones_like(total[where]), accumulate=True)
            merged[name] = torch.where(count > 0, total / count.clamp(min=1), value)
        return merged
