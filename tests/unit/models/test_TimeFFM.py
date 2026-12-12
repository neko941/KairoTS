from typing import Any

import pytest
import torch
from fixtures.gpt2 import load_stub_backbone
from torch import Tensor

from kairots.models.TimeFFM import SHARED, TimeFFM, _FrozenBackbone
from kairots.runtime.contracts import Message
from kairots.strategies.TimeFFM import TimeFFM as Strategy

SMALL: dict[str, Any] = {
    "d_model": 16,
    "attention_heads": 2,
    "prototypes": 8,
    "prompt_tokens": 4,
    "embedding_dropout": 0.0,
    "attention_dropout": 0.0,
    "head_dropout": 0.0,
}


@pytest.fixture
def backbone(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {}

    def load(*, name: str, layers: int) -> _FrozenBackbone:
        calls["name"], calls["encoder_layers"] = name, layers
        return load_stub_backbone(name=name, layers=layers)

    monkeypatch.setattr(TimeFFM, "_load_backbone", staticmethod(load))
    return calls


def test_forecast_shape_is_channel_independent(backbone: dict[str, Any]) -> None:
    model = TimeFFM(config=TimeFFM.Config(**SMALL))
    assert model(batch_x=torch.randn(2, 96, 7)).shape == (2, 96, 7)
    assert backbone == {"name": "gpt2", "encoder_layers": 6}


def test_state_dict_excludes_the_backbone(backbone: dict[str, Any]) -> None:
    model = TimeFFM(config=TimeFFM.Config(**SMALL))
    keys = set(model.state_dict())
    assert not any(key.startswith("backbone.") for key in keys)
    assert any(key.startswith(SHARED) for key in keys)
    assert "head.weight" in keys and "head.bias" in keys
    assert sum(parameter.numel() for parameter in model.parameters()) > sum(
        value.numel() for value in model.state_dict().values()
    )


def test_state_dict_load_ignores_the_frozen_backbone(backbone: dict[str, Any]) -> None:
    model = TimeFFM(config=TimeFFM.Config(**SMALL))
    state = model.state_dict()
    restored = TimeFFM(config=TimeFFM.Config(**SMALL))
    restored.load_state_dict(state)
    with pytest.raises(RuntimeError, match="missing"):
        restored.load_state_dict(
            {key: value for key, value in state.items() if not key.startswith("head.")}
        )


def test_prompt_adaption_follows_the_paper(backbone: dict[str, Any]) -> None:
    model = TimeFFM(config=TimeFFM.Config(**SMALL))
    prompt = model.shared.prompt
    assert prompt is not None
    patches = torch.randn(2 * 7, 6, 16, requires_grad=True)
    tokens = prompt(patches=patches, embedding=model.backbone.embedding())
    assert tokens.shape == (2 * 7, 4, 16)
    tokens.sum().backward()
    assert prompt.prototype_projection.weight.grad is not None


def test_prompts_are_prepended_to_the_patches(backbone: dict[str, Any]) -> None:
    seen: list[int] = []
    model = TimeFFM(config=TimeFFM.Config(**SMALL, input_channels=3, output_channels=3))
    original = model.backbone.forward

    def record(*, inputs_embeds: Tensor) -> Tensor:
        seen.append(inputs_embeds.shape[1])
        return original(inputs_embeds=inputs_embeds)

    model.backbone.forward = record  # type: ignore[method-assign]
    model(batch_x=torch.randn(1, 96, 3))
    assert seen == [4 + 6]


def test_without_prompt_the_patches_go_alone(backbone: dict[str, Any]) -> None:
    seen: list[int] = []
    model = TimeFFM(
        config=TimeFFM.Config(
            **SMALL, prompt=False, input_channels=3, output_channels=3
        )
    )
    original = model.backbone.forward

    def record(*, inputs_embeds: Tensor) -> Tensor:
        seen.append(inputs_embeds.shape[1])
        return original(inputs_embeds=inputs_embeds)

    model.backbone.forward = record  # type: ignore[method-assign]
    assert model.shared.prompt is None
    assert model(batch_x=torch.randn(1, 96, 3)).shape == (1, 96, 3)
    assert seen == [6]


def test_normalization_makes_the_forecast_follow_scale_and_shift(
    backbone: dict[str, Any],
) -> None:
    model = TimeFFM(config=TimeFFM.Config(**SMALL))
    model.eval()
    batch = torch.randn(2, 96, 7)
    with torch.no_grad():
        moved = model(batch_x=3.0 * batch + 5.0)
        assert torch.allclose(moved, 3.0 * model(batch_x=batch) + 5.0, atol=1e-4)


def test_layers_configure_the_backbone_depth(backbone: dict[str, Any]) -> None:
    model = TimeFFM(config=TimeFFM.Config(**SMALL, encoder_layers=12))
    assert backbone["encoder_layers"] == 12
    assert len(model.backbone.model.blocks) == 12


def test_strategy_averages_only_the_global_encoder(backbone: dict[str, Any]) -> None:
    strategy = Strategy(config=Strategy.Config())
    global_params = {
        "shared.w": torch.zeros(2),
        "head.w": torch.ones(2),
    }
    assert strategy.build_downlink(
        global_params=global_params, client_id=0
    ).tensors.keys() == {"shared.w"}
    uplink, kept = strategy.split_state(parameters=global_params)
    assert uplink.keys() == {"shared.w"} and kept.keys() == {"head.w"}
    uplinks = [
        Message(
            sender="c", receiver="server", tensors={"shared.w": torch.full((2,), v)}
        )
        for v in (1.0, 3.0)
    ]
    merged = strategy.aggregate(uplinks=uplinks, global_params=global_params)
    assert merged["shared.w"].tolist() == [2.0, 2.0]
    assert merged["head.w"].tolist() == [1.0, 1.0]


def test_global_head_and_no_communication_switches(backbone: dict[str, Any]) -> None:
    global_params = {"shared.w": torch.zeros(2), "head.w": torch.ones(2)}
    shared_head = Strategy(config=Strategy.Config(personalized_head=False))
    assert set(
        shared_head.build_downlink(global_params=global_params, client_id=0).tensors
    ) == set(global_params)
    local_only = Strategy(config=Strategy.Config(communicate=False))
    assert (
        local_only.build_downlink(global_params=global_params, client_id=0).tensors
        == {}
    )
    uplink, kept = local_only.split_state(parameters=global_params)
    assert uplink == {} and kept == global_params
