from typing import Any

import pytest
import torch
from torch.nn import functional

from kairots.models.FeDPM import SHARED, USAGE, FeDPM


def _config(**fields: Any) -> FeDPM.Config:
    base: dict[str, Any] = {
        "input_length": 16,
        "output_length": 8,
        "input_channels": 3,
        "output_channels": 3,
        "memory_size": 8,
        "memory_dimension": 16,
        "encoder_hidden": 32,
        "encoder_heads": 4,
        "decoder_width": 16,
        "decoder_hidden": 32,
        "decoder_heads": 2,
        "mustd_hidden": (32,),
    }
    return FeDPM.Config(**{**base, **fields})


def test_channel_independent_forecasts_every_input_channel() -> None:
    """M01: each channel is an independent univariate series, and every input channel is forecast."""
    torch.manual_seed(0)
    model = FeDPM(config=_config()).eval()
    batch_x = torch.randn(2, 16, 3)
    output = model(batch_x=batch_x)
    assert output.shape == (2, 8, 3)
    changed = batch_x.clone()
    changed[..., 0] = torch.randn(2, 16)
    other = model(batch_x=changed)
    torch.testing.assert_close(other[..., 1:], output[..., 1:])
    assert FeDPM(config=_config(input_channels=1, output_channels=1))(
        batch_x=torch.randn(2, 16, 1)
    ).shape == (2, 8, 1)
    with pytest.raises(ValueError, match="output_channels must equal input_channels"):
        _config(output_channels=1)


def test_instance_normalization_round_trips_a_level_shift() -> None:
    """M02: series are normalized by their instance mean and deviation and the forecast is de-normalized."""
    torch.manual_seed(0)
    model = FeDPM(config=_config()).eval()
    batch_x = torch.randn(2, 16, 3)
    torch.testing.assert_close(
        model(batch_x=batch_x + 5.0), model(batch_x=batch_x) + 5.0, atol=1e-4, rtol=1e-4
    )
    assert model.revin_in.detach_scale and model.revin_out.detach_scale


def test_patches_pad_the_tail_to_the_ceiling_count() -> None:
    """M03: non-overlapping patches of length and stride `compression_factor`, tail replication-padded."""
    model = FeDPM(config=_config(input_length=18))
    assert model.patches == 5
    assert model.encoder.backbone.position.shape == (1, 5, 16)
    assert model.state_dict()["decoder.backbone.position.encoding"].shape == (5, 1, 16)
    assert model(batch_x=torch.randn(2, 18, 3)).shape == (2, 8, 3)


@pytest.mark.parametrize("encoder", ["transformer", "fc", "lstm", "gru", "cnn"])
@pytest.mark.parametrize("decoder", ["transformer", "fc", "lstm", "gru", "cnn"])
def test_every_backbone_pair_trains(encoder: str, decoder: str) -> None:
    """M04, M06, M19: every official encoder and decoder backbone trains end to end."""
    model = FeDPM(config=_config(encoder_type=encoder, decoder_type=decoder))
    batch_x, batch_y = torch.randn(2, 16, 3), torch.randn(2, 8, 3)
    loss = model.local_loss(batch_x=batch_x, batch_y=batch_y)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.pmr.embedding.weight.grad is not None


@pytest.mark.parametrize("factor", [4, 8, 12, 16])
def test_cnn_compression_factors(factor: int) -> None:
    """M04, M06: the CNN encoder downsamples and the CNN decoder upsamples by `compression_factor`."""
    model = FeDPM(
        config=_config(
            input_length=48,
            encoder_type="cnn",
            decoder_type="cnn",
            compression_factor=factor,
        )
    )
    assert model.encoder(torch.randn(2, 48)).shape == (2, 16, 48 // factor)
    assert model(batch_x=torch.randn(2, 48, 3)).shape == (2, 8, 3)
    with pytest.raises(ValueError, match="divisible"):
        _config(input_length=50, encoder_type="cnn", compression_factor=4)


def test_cnn_encoder_projection_has_no_relu() -> None:
    """M04: the official CNN encoder ends in a linear 1x1 projection, so its codes can be negative."""
    torch.manual_seed(0)
    model = FeDPM(config=_config(encoder_type="cnn"))
    assert (model.encoder(torch.randn(4, 16)) < 0).any()


def test_pmr_retrieves_the_nearest_prototype_with_a_straight_through_gradient() -> None:
    """M05: nearest-L2 retrieval, codebook plus commitment loss, straight-through gradient and usage counts."""
    torch.manual_seed(0)
    model = FeDPM(config=_config())
    latent = torch.randn(3, 16, 4, requires_grad=True)
    quantized, loss, indices = model.pmr(latent)
    weight = model.pmr.embedding.weight
    flat = latent.permute(0, 2, 1).reshape(-1, 16)
    nearest = torch.cdist(flat, weight).argmin(dim=1)
    assert torch.equal(indices.flatten(), nearest)
    torch.testing.assert_close(
        quantized.permute(0, 2, 1).reshape(-1, 16), weight[nearest]
    )
    expected = functional.mse_loss(
        weight[nearest], flat.detach()
    ) + 0.25 * functional.mse_loss(weight[nearest].detach(), flat)
    torch.testing.assert_close(loss, expected)
    quantized.sum().backward()
    assert latent.grad is not None
    torch.testing.assert_close(latent.grad, torch.ones_like(latent))
    model.local_loss(batch_x=torch.randn(2, 16, 3), batch_y=torch.randn(2, 8, 3))
    assert model.pmr.usage.sum().item() == 2 * 3 * 4
    model.reset_usage()
    assert model.pmr.usage.sum().item() == 0


def test_memory_and_usage_are_the_shared_keys() -> None:
    """M05, M10: the memory and its usage counts are the keys the strategy exchanges."""
    model = FeDPM(config=_config())
    assert SHARED == "pmr.embedding.weight" and USAGE == "pmr.usage"
    assert SHARED in model.state_dict() and USAGE in model.state_dict()


def test_mustd_needs_the_official_objective_and_denormalizes_with_residuals() -> None:
    """M07: MuStd adds its predicted residuals to the input statistics (official Client.py:362)."""
    with pytest.raises(ValueError, match="code"):
        _config(mustd=True)
    torch.manual_seed(0)
    model = FeDPM(config=_config(reference="code", mustd=True)).eval()
    batch_x = torch.randn(2, 16, 3)
    output = model(batch_x=batch_x)
    normalized = model.revin_in(features=batch_x, mode="norm")
    codes, _, _ = model._encode(normalized=normalized)
    prediction = model._decode(codes=codes, batch=2)
    mean, stdev = model._mustd(series=batch_x)
    input_mean, input_stdev = model._statistics(revin=model.revin_in)
    expected = prediction * (stdev + input_stdev) + (mean + input_mean)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("fields", "terms"),
    [
        ({}, "paper"),
        ({"reference": "code"}, "official"),
        ({"reference": "code", "mustd": True}, "mustd"),
    ],
)
def test_objectives_match_their_definitions(fields: dict[str, Any], terms: str) -> None:
    """M08: the paper loss (Eq. 5-8) and the official composite loss with and without MuStd (Client.py:230-247)."""
    torch.manual_seed(0)
    model = FeDPM(config=_config(encoder_dropout=0.0, mustd_dropout=0.0, **fields))
    batch_x, batch_y = torch.randn(2, 16, 3), torch.randn(2, 8, 3)
    loss = model.local_loss(batch_x=batch_x, batch_y=batch_y)
    normalized = model.revin_in(features=batch_x, mode="norm")
    mean_in, stdev_in = model.revin_in.mean, model.revin_in.stdev
    assert mean_in is not None and stdev_in is not None
    codes, vq_loss, _ = model._encode(normalized=normalized)
    prediction = model._decode(codes=codes, batch=2)
    if terms == "paper":
        expected = (
            functional.smooth_l1_loss(
                prediction * stdev_in + mean_in, batch_y, beta=0.1
            )
            + vq_loss
        )
    else:
        target = model.revin_out(features=batch_y, mode="norm")
        expected = functional.smooth_l1_loss(prediction, target, beta=0.1) + vq_loss
        if terms == "official":
            expected = expected + functional.smooth_l1_loss(
                prediction * stdev_in + mean_in, batch_y, beta=0.1
            )
        else:
            mean_out, stdev_out = model.revin_out.mean, model.revin_out.stdev
            assert mean_out is not None and stdev_out is not None
            mean, stdev = model._mustd(series=batch_x)
            expected = (
                expected
                + functional.smooth_l1_loss(mean_out - mean_in, mean, beta=0.1)
                + functional.smooth_l1_loss(stdev_out - stdev_in, stdev, beta=0.1)
                + functional.smooth_l1_loss(
                    prediction * (stdev + stdev_in) + (mean + mean_in),
                    batch_y,
                    beta=0.1,
                )
            )
    torch.testing.assert_close(loss, expected)
