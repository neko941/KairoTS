from typing import Any

import pytest
import torch
from torch import Tensor

from kairots.models.TSMixer import TSMixer


def _model(**fields: Any) -> TSMixer:
    base = dict(
        input_length=16,
        output_length=4,
        input_channels=3,
        output_channels=3,
        hidden=8,
        dropout=0.0,
    )
    return TSMixer(config=TSMixer.Config(**{**base, **fields}))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"norm": "layer"},
        {"pre_norm": False},
        {"feature_mixing": False},
        {"revin": False, "activation": "gelu"},
        {"output_channels": 1},
    ],
)
def test_every_option_trains_every_parameter(fields: dict[str, Any]) -> None:
    torch.manual_seed(0)
    model = _model(**fields)
    output = model(batch_x=torch.randn(4, 16, 3))
    assert output.shape == (4, 4, fields.get("output_channels", 3))
    output.square().mean().backward()
    assert all(item.grad is not None for item in model.parameters())


def test_one_layer_follows_the_equations() -> None:
    torch.manual_seed(0)
    model, batch_x = _model(encoder_layers=1, revin=False), torch.randn(5, 16, 3)
    layer: Any = model.encoder[0]

    def norm(values: Tensor) -> Tensor:
        # One statistic per (time step, channel) entry.
        centred = values - values.mean(dim=0)
        return centred / (values.var(dim=0, unbiased=False) + 1e-3).sqrt()

    time = layer.time_linear
    mixed = torch.einsum("bti,st->bsi", norm(batch_x), time.weight)
    hidden = batch_x + torch.relu(mixed + time.bias[:, None])
    expand, contract = layer.feature_mixing[0], layer.feature_mixing[3]
    features = torch.relu(norm(hidden) @ expand.weight.T + expand.bias)
    hidden = hidden + features @ contract.weight.T + contract.bias
    expected = torch.einsum("bti,ht->bhi", hidden, model.head.weight)
    expected = expected + model.head.bias[:, None]
    assert torch.allclose(model(batch_x=batch_x), expected, atol=1e-5)


def test_without_feature_mixing_channels_are_independent() -> None:
    torch.manual_seed(0)
    batch_x = torch.randn(4, 16, 3)
    changed = batch_x.clone()
    changed[..., 0] += torch.randn(4, 16)
    for mixing in (False, True):
        model = _model(feature_mixing=mixing).eval()
        same = torch.allclose(
            model(batch_x=batch_x)[..., 1:], model(batch_x=changed)[..., 1:], atol=1e-6
        )
        assert same is not mixing


def test_more_outputs_than_inputs_is_refused() -> None:
    with pytest.raises(ValueError, match="output_channels"):
        _model(output_channels=4)
