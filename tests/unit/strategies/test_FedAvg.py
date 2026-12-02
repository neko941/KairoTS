from __future__ import annotations

import pytest
import torch

from kairots.runtime.contracts import ClientState, Message, Result
from kairots.strategies.FedAvg import FedAvg


def test_fedavg_is_exact_sample_weighted_mean() -> None:
    strategy = FedAvg(config=FedAvg.Config())
    results = [
        Result(
            operation_id=(0, index, "fit"),
            uplink=Message(
                sender="client",
                receiver="server",
                tensors={"p": torch.tensor([value])},
                scalars={"train_samples": float(count)},
            ),
            state=ClientState(version=1),
            metrics={},
            # Unsent counts never weight the average: only the uplink does.
            train_samples=100,
        )
        for index, value, count in ((0, 1.0, 1), (1, 4.0, 3))
    ]
    assert (
        strategy.aggregate(
            uplinks=[result.uplink for result in results], global_params={}
        )["p"].item()
        == 3.25
    )
    for result in results:
        result.uplink.scalars = {}
    with pytest.raises(KeyError, match="train_samples"):
        strategy.aggregate(
            uplinks=[result.uplink for result in results], global_params={}
        )
