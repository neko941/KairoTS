from __future__ import annotations

import pytest

from kairots.models.base import Sliceable
from kairots.registry import get, names
from kairots.runtime.contracts import Message


def _sliceable() -> list[str]:
    """Every model a width-cutting strategy accepts: those that inherit `Sliceable`."""
    return [
        name
        for name in names(category="models")
        if issubclass(get(category="models", name=name), Sliceable)
    ]


def test_sliceable_models() -> None:
    """The models whose widths the `Sliced` family cuts, named once by the mixin."""
    assert _sliceable() == [
        "Autoformer",
        "CNN",
        "GRU",
        "Informer",
        "LSTM",
        "PatchTST",
        "PiXTime",
        "PsLSTM",
        "RNN",
        "TimeMixer",
        "TimesNet",
        "Transformer",
        "iFlashformer",
        "iFlowformer",
        "iInformer",
        "iReformer",
        "iTransformer",
        "xLSTM",
        "xLSTMTime",
    ]
    for strategy in ("HeteroFL", "FederatedDropout", "FedRolex", "FjORD", "eFD"):
        assert get(category="strategies", name=strategy).MODELS == ("Sliceable",)


@pytest.mark.parametrize("strategy_name", ["HeteroFL", "FederatedDropout", "FedRolex"])
def test_submodel_cuts_every_listed_model(strategy_name: str) -> None:
    """Each model that inherits `Sliceable`: the downlink loads into the submodel and averages back."""
    from types import SimpleNamespace

    recipe = get(category="strategies", name=strategy_name)
    for model in _sliceable():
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
