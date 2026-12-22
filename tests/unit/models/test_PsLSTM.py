from __future__ import annotations

from typing import Any

import pytest
import torch
from fixtures.xlstm_upstream import copy_upstream_blocks, upstream_stack

from kairots.models.PsLSTM import PsLSTM


def _config(**fields: Any) -> PsLSTM.Config:
    values: dict[str, Any] = dict(
        input_length=22,
        output_length=5,
        input_channels=3,
        patch_length=6,
        stride=4,
        d_model=16,
        d_ff=64,
        encoder_layers=2,
        heads=2,
    )
    return PsLSTM.Config(**{**values, **fields})


def test_pslstm_patches_without_padding_and_keeps_channels_apart() -> None:
    config = _config(input_length=25)
    assert config.patches == 5
    model = PsLSTM(config=config).eval()
    batch_x = torch.randn(2, 25, 3)
    output = model(batch_x=batch_x)
    assert output.shape == (2, 5, 3)
    changed = batch_x.clone()
    changed[:, 22:] += 1.0
    torch.testing.assert_close(model(batch_x=changed), output)
    changed = batch_x.clone()
    changed[..., 1] += 1.0
    altered = model(batch_x=changed)
    torch.testing.assert_close(altered[..., [0, 2]], output[..., [0, 2]])
    assert not torch.allclose(altered[..., 1], output[..., 1])


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"d_model": 15}, "divide by heads"),
        ({"patch_length": 23}, "patch_length"),
        ({"stride": 0}, "stride"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_pslstm_config_limits(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**fields)


@pytest.mark.upstream
def test_pslstm_matches_the_official_pipeline() -> None:
    """Official `models/P_sLSTM.py`: unfold, linear, block stack, flatten, linear."""
    pytest.importorskip("xlstm")
    torch.manual_seed(0)
    config = _config()
    ours = PsLSTM(config=config).eval()
    stack = upstream_stack(
        cell="sLSTM", width=16, length=5, blocks=2, heads=2, conv1d_kernel_size=4
    )
    copy_upstream_blocks(ours=ours.encoder, upstream=stack.blocks)
    batch_x = torch.randn(4, 22, 3)
    with torch.no_grad():
        ours.encoder_norm.weight.copy_(stack.post_blocks_norm.weight)
        series = batch_x.permute(0, 2, 1).reshape(12, 22)
        encoded = stack(ours.encoder_embedding(series.unfold(1, 6, 4)))
        expected = ours.head(encoded.reshape(12, -1)).reshape(4, 3, 5).permute(0, 2, 1)
        actual = ours(batch_x=batch_x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
