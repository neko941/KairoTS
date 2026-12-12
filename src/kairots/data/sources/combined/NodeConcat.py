"""Node concatenation: `ColumnConcat` over the nodes of one spatio-temporal network.

The member (see `kinds/SpatioTemporal.py`) is split into one client per node, named by its integer id.
`ColumnConcat` then joins them, so the channels are `<node>/<channel>`, node-major: the last channel is the last node's.
`channels` keeps only some member channels (TSLib's PEMS loader keeps `flow`).
`input_channels` is derived from the member's `node_count`, so configs need not list hundreds of names.
`PerNode` is the per-node alternative (one client per node)."""

from dataclasses import dataclass
from typing import Any

import polars as pl

from kairots.data.sources.combined.ColumnConcat import ColumnConcat


@dataclass(kw_only=True)
class NodeConcat(ColumnConcat):
    GROUP = "Composition"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(ColumnConcat.Config):
        name: str = "NodeConcat"
        member: str = "PeMS"
        raw_path: str = "datasets/PeMS/raw"
        channels: tuple[str, ...] = ("flow",)
        # Derived from the member; a declared value must match.
        input_channels: tuple[str, ...] = ()

        def __post_init__(self) -> None:
            member_type, member_config = NodeConcat._member(config=self)
            if not hasattr(member_type, "node_count"):
                raise ValueError(f"{self.member} declares no node_count")
            channels = tuple(self.channels) or tuple(member_config.input_channels)
            names = tuple(
                f"{node}/{channel}"
                for node in range(member_type.node_count(config=member_config))
                for channel in channels
            )
            if self.input_channels and tuple(self.input_channels) != names:
                raise ValueError(
                    "NodeConcat input_channels are derived from the member"
                )
            self.input_channels = names

    @staticmethod
    def _clients(*, member: Any) -> list[tuple[str, pl.DataFrame]]:
        (_, network), *rest = member.clients
        if rest:
            raise ValueError(f"{member.name} has more than one network")
        nodes = network.sort("node", maintain_order=True).partition_by(
            "node", as_dict=True
        )
        return [(str(node), frame.drop("node")) for (node,), frame in nodes.items()]
