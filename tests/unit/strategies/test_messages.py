from __future__ import annotations

import inspect

import pytest
import torch

from kairots.registry import get, names
from kairots.runtime.contracts import Message


def test_server_hooks_see_only_uplink_messages() -> None:
    # The server is billed for and may read only what crossed the network.
    for name in names(category="strategies"):
        strategy_type = get(category="strategies", name=name)
        for hook in ("aggregate", "broadcast"):
            parameters = inspect.signature(getattr(strategy_type, hook)).parameters
            assert "uplinks" in parameters and "results" not in parameters, (name, hook)


def test_messages_carry_only_billable_values() -> None:
    message = Message(
        sender="client:0",
        receiver="server",
        tensors={"p": torch.zeros(3)},
        scalars={"train_samples": 5, "tau": 2.5},
    )
    assert message.billed_bytes == 3 * 4 + 2 * 4
    with pytest.raises(TypeError, match="scalar 'mask'"):
        Message(sender="a", receiver="b", scalars={"mask": [1, 0]})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="scalar 'flag'"):
        Message(sender="a", receiver="b", scalars={"flag": True})
    with pytest.raises(TypeError, match="tensor 'p'"):
        Message(sender="a", receiver="b", tensors={"p": [0.0]})  # type: ignore[dict-item]
