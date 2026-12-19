from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from kairots.models.CNN import CNN
from kairots.models.Transformer import Transformer
from kairots.runtime.contracts import Message
from kairots.strategies.NeFL import NeFL

TRANSFORMER = Transformer.Config(
    head="Classification",
    input_length=8,
    input_channels=2,
    d_model=8,
    d_ff=16,
    attention_heads=2,
    encoder_layers=3,
    num_classes=3,
    step_sizes=True,
)


def _strategy(*, model: object, **fields: Any) -> NeFL:
    strategy = NeFL(config=NeFL.Config(join_ratio=1.0, **fields))
    strategy.setup(experiment=SimpleNamespace(model=model))
    return strategy


def test_nefl_clients_draw_within_their_tier_range() -> None:
    strategy = _strategy(model=CNN.Config(hidden_sizes=(4, 8)), flex=1)
    clients = list(range(10))
    for iteration in range(5):
        strategy.select_clients(client_ids=clients, current_iteration=iteration, seed=0)
        for client, submodel in strategy.submodels.items():
            tier = strategy.fixed[client]
            assert abs(submodel - tier) <= 1
    assert strategy.inconsistent and all(
        ".norm." in name for name in strategy.inconsistent
    )


def test_nefl_averages_step_sizes_per_submodel_and_skips_layers() -> None:
    strategy = _strategy(
        model=TRANSFORMER,
        model_rates=(0.5, 1.0),
        submodel_layers=((0,), (0, 1, 2)),
        flex=0,
    )
    strategy.select_clients(client_ids=[0, 1, 2, 3], current_iteration=0, seed=0)
    assert strategy.submodels == {0: 0, 1: 0, 2: 1, 3: 1}
    global_params = dict(Transformer(config=TRANSFORMER).state_dict())
    small = strategy.build_downlink(global_params=global_params, client_id=0)
    assert not any(name.startswith("encoder.1.") for name in small.tensors)
    uplinks = []
    for client, step in ((0, 2.0), (1, 4.0), (2, 0.5), (3, 1.5)):
        sent = strategy.build_downlink(global_params=global_params, client_id=client)
        tensors = dict(sent.tensors)
        tensors["encoder.0.attention_step"] = torch.tensor(step)
        uplinks.append(
            Message(
                sender=f"client:{client}",
                receiver="server",
                tensors=tensors,
                scalars={},
            )
        )
    merged = strategy.aggregate(uplinks=uplinks, global_params=global_params)
    assert strategy.copies[0]["encoder.0.attention_step"] == pytest.approx(3.0)
    assert strategy.copies[1]["encoder.0.attention_step"] == pytest.approx(1.0)
    assert merged["encoder.0.attention_step"] == pytest.approx(1.0)
    assert strategy.copies[0]["encoder.2.attention_step"] == pytest.approx(1.0)


def test_nefl_fixed_step_sizes_take_no_gradient_and_depth_needs_steps() -> None:
    strategy = _strategy(model=TRANSFORMER, learnable_step=False)
    job = SimpleNamespace(
        downlink=SimpleNamespace(tensors={"encoder.0.attention_step": 1, "x": 0})
    )
    client = strategy.client_for(rate=1.0, scaled=(), labels=(), job=cast(Any, job))
    assert client.frozen == ("encoder.0.attention_step",)
    with pytest.raises(ValueError, match="step_sizes"):
        _strategy(model=CNN.Config(), submodel_layers=((0,),) * 5)
