from __future__ import annotations

from typing import Any

import pytest
import torch
from fixtures.xlstm_upstream import copy_upstream_blocks, upstream_stack

from kairots.layers.SeriesDecomposition import decompose
from kairots.models.xLSTMMixer import xLSTMMixer

# The released modes and backbones, each as the fields that select it.
VARIANTS: dict[str, dict[str, Any]] = {
    "full": {},
    "convolution": {"conv1d_kernel_size": 4, "encoder_layers": 2},
    "dlinear": {"forecast": "DLinear"},
    "no-time-mixing": {"forecast": "none"},
    "no-initial-tokens": {"initial_tokens": 0},
    "second-view-zeros": {"second_view": "zeros"},
    "one-view": {"second_view": "none"},
    "time-stride": {"stride_over": "time", "heads": 2},
    "mlstm": {"cell": "mLSTM", "heads": 4, "conv1d_kernel_size": 4},
    "linear-only": {"cell": "none", "second_view": "zeros", "initial_tokens": 0},
    "packing": {"packing": 2, "initial_tokens": 0},
}


def _config(**fields: Any) -> xLSTMMixer.Config:
    values: dict[str, Any] = dict(
        input_length=30,
        output_length=5,
        input_channels=4,
        d_model=16,
        d_ff=64,
        heads=2,
        dropout=0.0,
        initial_tokens=2,
        revin_affine=False,
    )
    return xLSTMMixer.Config(**{**values, **fields})


@pytest.mark.parametrize("fields", VARIANTS.values(), ids=VARIANTS)
def test_xlstm_mixer_variants_train(fields: dict[str, Any]) -> None:
    torch.manual_seed(0)
    model = xLSTMMixer(config=_config(revin_affine=True, **fields))
    output = model(batch_x=torch.randn(3, 30, 4))
    assert output.shape == (3, 5, 4)
    output.square().sum().backward()
    for name, parameter in model.named_parameters():
        if parameter.numel():
            assert parameter.grad is not None, name
            assert parameter.grad.isfinite().all(), name


def test_xlstm_mixer_second_view_reverses_the_latent_dimensions() -> None:
    torch.manual_seed(1)
    model = xLSTMMixer(config=_config(initial_tokens=0)).eval()
    tokens = torch.randn(2, 4, 16)
    views = model._refine(tokens=tokens)
    torch.testing.assert_close(views[..., 16:], model._encode(tokens=tokens.flip(-1)))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"d_model": 15}, "divide by heads"),
        ({"stride_over": "time", "heads": 4}, "divide by heads"),
        ({"packing": 3, "initial_tokens": 0}, "divide input_channels"),
        ({"packing": 2}, "no initial tokens"),
        ({"cell": "none"}, "cell 'none' needs"),
        ({"forecast": "Linear"}, "forecast"),
    ],
)
def test_xlstm_mixer_config_limits(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**fields)


def _official(*, model: xLSTMMixer, stack: Any, batch_x: torch.Tensor) -> torch.Tensor:
    """The official forward pass (`models/xlstm_mixer.py`) on this model's weights."""
    config = model.config
    mean = batch_x.mean(1, keepdim=True)
    scale = torch.sqrt(batch_x.var(1, keepdim=True, unbiased=False) + 1e-5)
    series = ((batch_x - mean) / scale).permute(0, 2, 1)
    temporal: dict[str, Any] = dict(model.temporal.items())
    maps = {name: module.linears[0] for name, module in temporal.items()}
    if config.forecast == "NLinear":
        series = maps["last"](series - series[..., -1:]) + series[..., -1:]
    elif config.forecast == "DLinear":
        parts = decompose(features=series.permute(0, 2, 1), kernel=25)
        seasonal, trend = (part.permute(0, 2, 1) for part in parts)
        series = maps["seasonal"](seasonal) + maps["trend"](trend)
    tokens = model.encoder_embedding(series)
    batch, variates, width = tokens.shape
    packing, count = config.packing, config.initial_tokens
    if packing > 1:
        rows = variates // packing
        joined = torch.empty(batch, rows, width * packing)
        for part in range(packing):
            joined[..., part::packing] = tokens[:, part * rows : (part + 1) * rows]
        tokens = joined
    tokens = torch.cat([model.initial_tokens.repeat(batch, 1, 1), tokens], dim=1)
    dim = -1
    if config.stride_over == "time":
        tokens, dim = tokens.permute(0, 2, 1), 1
    if config.cell == "none":
        views = [tokens, torch.zeros_like(tokens)]
    else:
        views = [stack(tokens)]
        if config.second_view == "reversed":
            views.append(stack(torch.flip(tokens, [dim])))
        elif config.second_view == "zeros":
            views.append(torch.zeros_like(views[0]))
    encoded = torch.cat(views, dim=dim)
    if config.stride_over == "time":
        encoded = encoded.permute(0, 2, 1)
    encoded = encoded[:, count:]
    if packing > 1:
        split = torch.empty(batch, variates, encoded.shape[-1] // packing)
        for part in range(packing):
            split[:, part::packing] = encoded[..., part::packing]
        encoded = split
    return model.head(encoded).permute(0, 2, 1) * scale + mean


@pytest.mark.upstream
@pytest.mark.parametrize("fields", VARIANTS.values(), ids=VARIANTS)
def test_xlstm_mixer_matches_the_official_pipeline(fields: dict[str, Any]) -> None:
    pytest.importorskip("xlstm")
    torch.manual_seed(2)
    config = _config(**fields)
    model = xLSTMMixer(config=config).eval()
    stack = None
    if config.cell != "none":
        tokens = config.input_channels // config.packing + config.initial_tokens
        stack = upstream_stack(
            cell=config.cell,
            width=config.token_width,
            length=config.d_model if config.stride_over == "time" else tokens,
            blocks=config.encoder_layers,
            heads=config.heads,
            conv1d_kernel_size=config.conv1d_kernel_size,
            bias=True,
        )
        copy_upstream_blocks(ours=model.encoder, upstream=stack.blocks)
        norm: Any = model.encoder_norm
        norm.weight.data.copy_(stack.post_blocks_norm.weight.data)
    batch_x = torch.randn(3, 30, 4)
    with torch.no_grad():
        expected = _official(model=model, stack=stack, batch_x=batch_x)
        actual = model(batch_x=batch_x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
