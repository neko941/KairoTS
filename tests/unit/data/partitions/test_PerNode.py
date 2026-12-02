from __future__ import annotations

import polars as pl
import pytest


def test_per_node_partitions_sorted_sensor_series() -> None:
    from types import SimpleNamespace

    from kairots.data.partitions.PerNode import PerNode

    frame = pl.DataFrame(
        {"date": [2, 1, 2, 1], "node": [0, 0, 1, 1], "v": [2, 1, 4, 3]}
    )
    source = SimpleNamespace(clients=[("Net", frame)])
    clients = PerNode(config=PerNode.Config()).clients(source=source)
    assert [(name, rows["date"].to_list()) for _, name, rows in clients] == [
        ("Net/node_0", [1, 2]),
        ("Net/node_1", [1, 2]),
    ]
    assert all("node" not in rows.columns for _, _, rows in clients)
    assert len(PerNode(config=PerNode.Config(nodes=(1,))).clients(source=source)) == 1
    with pytest.raises(ValueError, match="node 3"):
        PerNode(config=PerNode.Config(nodes=(3,))).clients(source=source)
    with pytest.raises(ValueError, match="no node column"):
        PerNode(config=PerNode.Config()).clients(
            source=SimpleNamespace(clients=[("Net", frame.drop("node"))])
        )
