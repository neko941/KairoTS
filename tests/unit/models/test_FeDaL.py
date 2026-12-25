"""FeDaL's backbone: what a patch may see, how positions enter, and both output layouts."""

from typing import Any

import pytest
import torch

from kairots.models.FeDaL import FeDaL, rotate

CODE = {"causal": False, "position": "rotary", "norm": "batch"}


def _model(**options: Any) -> FeDaL:
    torch.manual_seed(0)
    values: dict[str, Any] = {
        "input_length": 32,
        "patch_length": 8,
        "stride": 8,
        "d_model": 16,
        "d_ff": 16,
        "encoder_layers": 2,
        "attention_heads": 2,
    }
    return FeDaL(config=FeDaL.Config(**{**values, **options})).eval()


@pytest.mark.parametrize("causal", [True, False])
def test_only_the_causal_form_hides_later_patches(causal: bool) -> None:
    model = _model(causal=causal)
    patches = torch.randn(2, 3, 4, 8)
    changed = patches.clone()
    changed[:, :, 3] += 1
    first, second = model.latent(patches=patches), model.latent(patches=changed)
    assert torch.allclose(first[:, :, :3], second[:, :, :3]) == causal
    assert not torch.allclose(first[:, :, 3], second[:, :, 3])


@pytest.mark.parametrize("options", [{}, CODE])
def test_channels_do_not_mix_and_order_matters(options: Any) -> None:
    model = _model(**options)
    batch = torch.randn(2, 32, 3)
    output = model.imputation(batch_x=batch)
    assert output.shape == (2, 32, 3)
    alone = model.imputation(batch_x=batch[..., 1:2])
    torch.testing.assert_close(output[..., 1:2], alone)
    swapped = model.imputation(batch_x=batch.roll(8, dims=1))
    assert not torch.allclose(swapped, output.roll(8, dims=1))


def test_rotary_products_depend_on_the_distance_alone() -> None:
    row = torch.randn(1, 1, 8).expand(1, 6, 8)
    turned = rotate(features=row)
    products = turned @ turned.transpose(1, 2)
    for shift in range(6):
        line = products[0].diagonal(shift)
        torch.testing.assert_close(line, line[:1].expand_as(line))


def test_forecasting_reads_the_latest_whole_patches() -> None:
    model = _model(head="Forecasting", output_length=5, stride=5)
    batch = torch.randn(2, 32, 3)
    output = model.forecasting(batch_x=batch)
    assert output.shape == (2, 5, 3)
    # Five patches of 8 at stride 5 cover the last 28 steps.
    batch[:, :4] = 0
    torch.testing.assert_close(model.forecasting(batch_x=batch), output)


def test_limits() -> None:
    with pytest.raises(ValueError, match="attention_heads"):
        _model(attention_heads=3)
    with pytest.raises(ValueError, match="exceeds"):
        _model(patch_length=64)
