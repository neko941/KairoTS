"""Node concatenation: `ColumnConcat` over the nodes of one spatio-temporal network.

The network (see `kinds/SpatioTemporal.py`) is split into one client per node, named by its integer id.
`ColumnConcat` then joins them, so the channels are `<node>/<channel>`, node-major: the last channel is the last node's.
`channels` keeps only some dataset channels (TSLib's PEMS loader keeps `flow`).
`part` divides a network between clients: `[1, 4]` is the second of four parts, each a block of consecutive nodes of nearly equal size.
Give each client group a part of its own.
The joined names come from the dataset's `node_count`, so configs need not list hundreds of them.
`PerNode` is the per-node alternative (one client per node)."""

from dataclasses import dataclass
from typing import Any

import polars as pl

from kairots.data.combined.base import Joining
from kairots.data.kinds.base import Source
from kairots.registry import get


class NodeConcat(Joining):
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Joining.Config):
        name: str = "NodeConcat"
        channels: tuple[str, ...] = ("flow",)
        # Which part of the network, counted from 0, and how many parts there are.
        part: tuple[int, int] = (0, 1)

        def __post_init__(self) -> None:
            index, parts = self.part
            if not 0 <= index < parts:
                raise ValueError(
                    "NodeConcat part is [index, parts] with 0 <= index < parts"
                )

    @classmethod
    def channels(cls, *, config: Any, source: Any) -> tuple[str, ...]:
        source_type = get(category="data/sources", name=source.name)
        if not hasattr(source_type, "node_count"):
            raise ValueError(f"{source.name} declares no node_count")
        nodes = source_type.node_count(config=source)
        index, parts = config.part
        if parts > nodes:
            raise ValueError(
                f"{source.name} has {nodes} nodes, fewer than {parts} parts"
            )
        return tuple(
            f"{node}/{channel}"
            for node in range(nodes * index // parts, nodes * (index + 1) // parts)
            for channel in tuple(config.channels) or tuple(source.input_channels)
        )

    @staticmethod
    def _clients(*, config: Any, loaded: Source) -> list[tuple[str, pl.DataFrame]]:
        (_, network), *rest = loaded.clients
        if rest:
            raise ValueError(f"{loaded.name} has more than one network")
        nodes = network.sort("node", maintain_order=True).partition_by(
            "node", as_dict=True
        )
        index, parts = config.part
        start, stop = (len(nodes) * edge // parts for edge in (index, index + 1))
        return [
            (str(node), frame.drop("node"))
            for (node,), frame in list(nodes.items())[start:stop]
        ]
