from __future__ import annotations

from typing import Any

import pytest
import torch
from fixtures.xlstm_upstream import copy_upstream_blocks, upstream_stack

from kairots.layers.SeriesDecomposition import decompose
from kairots.models.xLSTMTime import xLSTMTime


def _model(**fields: Any) -> xLSTMTime:
    values: dict[str, Any] = dict(
        input_length=40,
        output_length=6,
        input_channels=5,
        d_model=16,
        d_ff=64,
        encoder_layers=2,
        heads=4,
    )
    torch.manual_seed(0)
    return xLSTMTime(config=xLSTMTime.Config(**{**values, **fields}))


@pytest.mark.parametrize("cell", ["sLSTM", "mLSTM"])
def test_xlstm_time_batch_norm_normalizes_each_variate(cell: str) -> None:
    model = _model(cell=cell)
    seen: list[torch.Tensor] = []
    model.encoder[0].register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["features"]), with_kwargs=True
    )
    assert model(batch_x=torch.randn(8, 40, 5)).shape == (8, 6, 5)
    torch.testing.assert_close(seen[0].mean((0, 2)), torch.zeros(5), atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"d_model": 15}, "divide by heads"),
        ({"cell": "LSTM"}, "cell"),
    ],
)
def test_xlstm_time_config_limits(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model(**fields)


@pytest.mark.upstream
@pytest.mark.parametrize("cell", ["sLSTM", "mLSTM"])
def test_xlstm_time_matches_the_official_pipeline(cell: str) -> None:
    """Official `xlstm.py` inside `RevInCB`, which runs no batch norm."""
    pytest.importorskip("xlstm")
    ours = _model(cell=cell, batch_norm=False).eval()
    stack = upstream_stack(
        cell=cell,
        width=16,
        length=5,
        blocks=2,
        heads=4,
        conv1d_kernel_size=4,
        bias=True,
    )
    copy_upstream_blocks(ours=ours.encoder, upstream=stack.blocks)
    temporal: dict[str, Any] = dict(ours.temporal.items())
    batch_x = torch.randn(3, 40, 5)
    with torch.no_grad():
        ours.encoder_norm.weight.copy_(stack.post_blocks_norm.weight)
        mean = batch_x.mean(1, keepdim=True)
        scale = torch.sqrt(batch_x.var(1, keepdim=True, unbiased=False) + 1e-5)
        parts = decompose(features=(batch_x - mean) / scale, kernel=25)
        seasonal, trend = (part.permute(0, 2, 1) for part in parts)
        series = temporal["seasonal"].linears[0](seasonal)
        series = series + temporal["trend"].linears[0](trend)
        encoded = stack(ours.encoder_embedding(series))
        expected = ours.head(encoded).permute(0, 2, 1) * scale + mean
        actual = ours(batch_x=batch_x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
