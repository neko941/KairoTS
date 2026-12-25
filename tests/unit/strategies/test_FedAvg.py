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


def test_fedavg_matches_summing_each_weighted_tensor_bit_for_bit() -> None:
    generator = torch.Generator().manual_seed(0)
    counts = (7, 3, 11)
    uplinks = [
        Message(
            sender="client",
            receiver="server",
            tensors={
                "weight": torch.randn(5, 4, generator=generator),
                "double": torch.randn(3, generator=generator, dtype=torch.float64),
                "num_batches_tracked": torch.tensor(index + 2),
            },
            scalars={"train_samples": float(count)},
        )
        for index, count in enumerate(counts)
    ]
    merged = FedAvg(config=FedAvg.Config()).aggregate(uplinks=uplinks, global_params={})
    total = sum(counts)
    for key, value in merged.items():
        # The summation the batched path replaces.
        expected = sum(
            (
                message.tensors[key] * (count / total)
                for count, message in zip(counts, uplinks, strict=True)
            ),
            torch.zeros_like(uplinks[0].tensors[key]),
        )
        assert value.dtype == expected.dtype
        assert torch.equal(value, expected)


@pytest.mark.parametrize(
    "count, ratio, selected", [(100, 0.07, 7), (50, 0.14, 7), (10, 0.25, 3)]
)
def test_join_ratio_ignores_float_error(
    count: int, ratio: float, selected: int
) -> None:
    strategy = FedAvg(config=FedAvg.Config(join_ratio=ratio))
    chosen = strategy.select_clients(
        client_ids=list(range(count)), current_iteration=0, seed=0
    )
    assert len(chosen) == selected
