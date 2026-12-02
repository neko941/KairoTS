from __future__ import annotations

import torch

from kairots.runtime.contracts import ClientState, Message, Result
from kairots.strategies.Decentralized import Decentralized


def test_decentralized_exchange_gossips_metropolis_weighted_models() -> None:
    strategy = Decentralized(config=Decentralized.Config(topology="Ring"))
    results = [
        Result(
            operation_id=(0, client_id, "fit"),
            uplink=Message(sender=f"client:{client_id}", receiver="server"),
            state=ClientState(model_state={"p": torch.tensor(value)}),
            metrics={},
            train_samples=1,
        )
        for client_id, value in enumerate((0.0, 3.0, 6.0))
    ]
    messages = strategy.exchange(results=results)
    assert [result.state.model_state["p"].item() for result in results] == [
        3.0,
        3.0,
        3.0,
    ]
    assert len(messages) == 6
    assert sum(message.billed_bytes for message in messages) == 24
