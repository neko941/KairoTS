from __future__ import annotations

import pickle
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from kairots.models.CNN import CNN
from kairots.runtime.contracts import Message
from kairots.strategies.eFD import eFD

CONFIG = CNN.Config(
    input_length=8, input_channels=2, num_classes=3, hidden_sizes=(4, 8)
)


def _strategy(**fields: Any) -> eFD:
    strategy = eFD(config=eFD.Config(join_ratio=1.0, model_rates=(0.5, 1.0), **fields))
    strategy.setup(experiment=SimpleNamespace(model=CONFIG))
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    return strategy


def test_efd_trains_one_independent_model_per_tier() -> None:
    strategy = _strategy()
    global_params = dict(CNN(config=CONFIG).state_dict())
    small = strategy.build_downlink(global_params=global_params, client_id=0)
    assert small.tensors["classifier.weight"].shape == (3, 4)
    assert small.scalars == {"model_rate": 0.5}
    uplink = {
        name: torch.full_like(value, 5.0) if value.is_floating_point() else value
        for name, value in small.tensors.items()
    }
    merged = strategy.aggregate(
        uplinks=[
            Message(
                sender="client:0",
                receiver="server",
                tensors=uplink,
                scalars={"train_samples": 3.0},
            )
        ],
        global_params=global_params,
    )
    # The narrow tier's model moved; the widest tier's model, scored globally, did not.
    assert (strategy.models[0.5]["classifier.bias"] == 5.0).all()
    assert torch.equal(merged["classifier.weight"], global_params["classifier.weight"])


def test_fjord_efd_reaches_the_next_tier_with_capped_random_dropout() -> None:
    strategy = _strategy(variant="FjORD+eFD")
    global_params = dict(CNN(config=CONFIG).state_dict())
    message = strategy.build_downlink(global_params=global_params, client_id=0)
    assert message.scalars["model_rate"] == 1.0 and message.scalars["own_rate"] == 0.5
    assert message.tensors["classifier.weight"].shape == (3, 8)
    model = CNN(config=CONFIG)
    full = strategy.submodel_config(config=CONFIG, rate=1.0)
    client = eFD.Client(
        configs={0.5: strategy.submodel_config(config=CONFIG, rate=0.5), 1.0: full},
        own=0.5,
        dropout_cap=0.25,
        full=CONFIG,
    )
    statistics = {
        name: value.clone()
        for name, value in global_params.items()
        if "running" in name or "tracked" in name
    }
    prediction = client.dropped(
        model=model,
        configs=client.configs or {},
        local=dict(model.named_parameters()),
        statistics=statistics,
        width=1.0,
        step=0.3,
        device=torch.device("cpu"),
        batch_x=torch.randn(4, 8, 2),
    )
    assert prediction.shape == (4, 3)
    # Remote workers pickle the client, so it holds no closures.
    assert pickle.loads(pickle.dumps(client)).own == 0.5
    # A dropped pass at p = 1 keeps 0.75 of every width and updates those statistics in place.
    assert int(statistics["blocks.1.norm.num_batches_tracked"]) == 1
    assert (statistics["blocks.1.norm.running_mean"] != 0).sum() == 6


def test_efd_options_are_checked() -> None:
    with pytest.raises(ValueError, match="variant"):
        eFD.Config(variant="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="distillation"):
        eFD.Config(distill=True)
