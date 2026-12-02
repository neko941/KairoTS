"""Centralized baseline: one model trained on all clients' pooled train data.

Nothing crosses the network: the job is addressed from the server to itself.
Parameters matching a `frozen` pattern keep their values for the first `frozen_rounds` rounds (every round when it is unset).
PatchTST's linear probing freezes all but the head (`frozen: ["backbone.projection*", "backbone.positional", "backbone.layers.*"]`).
Its fine-tuning sets `frozen_rounds` to the probing rounds, then trains the whole network (Nie et al., ICLR 2023)."""

from dataclasses import dataclass
from typing import Any

from torch import Tensor

from kairots.runtime.contracts import Message
from kairots.strategies.Traditional import Traditional
from kairots.strategies.Transfer import Transfer


class Centralized(Traditional):
    GROUP = "Centralized"

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "Centralized"
        # fnmatch patterns of parameter names kept at their current values.
        frozen: tuple[str, ...] = ()
        frozen_rounds: int | None = None

        def __post_init__(self) -> None:
            if self.frozen_rounds is not None and self.frozen_rounds < 0:
                raise ValueError("Centralized frozen_rounds must be >= 0")

    config: Config

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        # The selected client's ClientState carries the server optimizer state.
        return [min(client_ids)]

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return Message(sender="server", receiver="server", tensors=global_params)

    def client_update(self, *, worker: Any, job: Any) -> Any:
        rounds = self.config.frozen_rounds
        frozen = rounds is None or job.operation_id[0] < rounds
        client = Transfer.Client(frozen=tuple(self.config.frozen) if frozen else ())
        return worker.update(job=job, client=client, client_ids=sorted(worker.records))

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if len(uplinks) != 1:
            raise ValueError("Centralized requires exactly one result")
        return uplinks[0].tensors
