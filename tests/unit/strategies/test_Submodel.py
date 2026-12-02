from __future__ import annotations

import pytest

from kairots.registry import get
from kairots.runtime.contracts import Message


@pytest.mark.parametrize("strategy_name", ["HeteroFL", "FederatedDropout"])
def test_submodel_cuts_every_listed_model(strategy_name: str) -> None:
    """Each model in MODELS: the downlink loads into the submodel and averages back."""
    from types import SimpleNamespace

    recipe = get(category="strategies", name=strategy_name)
    for model in recipe.MODELS:
        model_type = get(category="models", name=model)
        config = model_type.Config()
        strategy = recipe(
            config=recipe.Config(
                model_rates=(1.0, 0.5), assignment="fix", join_ratio=1.0
            )
        )
        strategy.setup(experiment=SimpleNamespace(model=config))
        global_params = dict(model_type(config=config).state_dict())
        strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
        message = strategy.build_downlink(global_params=global_params, client_id=1)
        model_type(
            config=strategy.submodel_config(config=config, rate=0.5)
        ).load_state_dict(message.tensors)
        merged = strategy.aggregate(
            uplinks=[
                Message(sender="client:1", receiver="server", tensors=message.tensors)
            ],
            global_params=global_params,
        )
        assert merged.keys() == global_params.keys(), model
