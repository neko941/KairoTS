"""Shared building blocks reproduce the per-model code they replaced."""

import math

import pytest
import torch
from torch import nn

from kairots.layers.DataEmbedding import token_convolution
from kairots.layers.FeedForward import FeedForward
from kairots.layers.PositionalEmbedding import PositionalEmbedding, sinusoid
from kairots.layers.RevIN import RevIN
from kairots.layers.SeriesDecomposition import decompose
from kairots.models.TimesNet import TimesNet


def test_feedforward_convolution_and_linear_compute_the_same_block() -> None:
    torch.manual_seed(0)
    convolution = FeedForward(d_model=4, d_ff=8, dropout=0.0, convolution=True)
    linear = FeedForward(d_model=4, d_ff=8, dropout=0.0)
    with torch.no_grad():
        for name in ("expand", "contract"):
            source, target = getattr(convolution, name), getattr(linear, name)
            target.weight.copy_(source.weight.squeeze(-1))
            target.bias.copy_(source.bias)
    features = torch.randn(2, 5, 4)
    assert torch.allclose(convolution(features), linear(features), atol=1e-6)
    hidden = torch.nn.functional.gelu(linear.expand(features))
    assert torch.allclose(linear(features), linear.contract(hidden))


def test_feedforward_keeps_the_layer_names_sliced_reads() -> None:
    block = FeedForward(d_model=4, d_ff=8, dropout=0.1, convolution=True, bias=False)
    assert set(block.state_dict()) == {"expand.weight", "contract.weight"}


def test_sinusoid_is_the_vaswani_table() -> None:
    table = sinusoid(rows=6, width=8)
    position, column = 3, 4
    angle = position / 10000 ** (column / 8)
    assert math.isclose(table[position, column], math.sin(angle), rel_tol=1e-5)
    assert math.isclose(table[position, column + 1], math.cos(angle), rel_tol=1e-5)
    assert torch.equal(PositionalEmbedding(d_model=8, max_length=6).pe[0], table)


def test_decompose_is_an_edge_padded_moving_average() -> None:
    features = torch.randn(2, 9, 3)
    seasonal, trend = decompose(features=features, kernel=5)
    padded = torch.cat(
        [features[:, :1].repeat(1, 2, 1), features, features[:, -1:].repeat(1, 2, 1)],
        dim=1,
    )
    expected = nn.AvgPool1d(kernel_size=5, stride=1)(padded.transpose(1, 2))
    assert torch.allclose(trend, expected.transpose(1, 2))
    assert torch.allclose(seasonal + trend, features, atol=1e-6)


def test_token_convolution_is_circular_and_seeded() -> None:
    torch.manual_seed(1)
    first = token_convolution(input_channels=3, d_model=4)
    torch.manual_seed(1)
    second = token_convolution(input_channels=3, d_model=4)
    assert first.bias is None and first.padding_mode == "circular"
    assert torch.equal(first.weight, second.weight)
    assert token_convolution(input_channels=3, d_model=4, bias=True).bias is not None


def test_timesnet_forecast_is_revin_normalized() -> None:
    """TimesNet's forecasting head normalizes per window exactly as its inline code did."""
    torch.manual_seed(0)
    config = TimesNet.Config(input_length=16, output_length=4, input_channels=2)
    model = TimesNet(config=config).eval()
    batch_x = torch.randn(3, 16, 2) * 5 + 2
    head = model.head
    means = batch_x.mean(dim=1, keepdim=True)
    stdev = torch.sqrt(
        (batch_x - means).var(dim=1, keepdim=True, unbiased=False) + 1e-5
    )
    with torch.no_grad():
        features = model.body.embed(batch_x=(batch_x - means) / stdev, marks=None)
        features = head.predict_linear(features.permute(0, 2, 1)).permute(0, 2, 1)
        features = model.body.transform(features=features)
        expected = head.projection(features)[:, -4:] * stdev + means
        assert torch.equal(model(batch_x=batch_x), expected)
    assert isinstance(head.revin, RevIN)


def test_revin_skips_missing_steps_and_bounds_the_deviation() -> None:
    present = torch.randn(2, 12, 3) * 4 + 7
    padded = torch.cat([torch.full((2, 5, 3), torch.nan), present], dim=1)
    plain = RevIN(input_channels=3, epsilon=0.0)
    skipping = RevIN(input_channels=3, skip_missing=True, minimum_deviation=1e-8)
    normalized = skipping(features=padded, mode="norm")
    assert normalized[:, :5].isnan().all()
    torch.testing.assert_close(
        normalized[:, 5:], plain(features=present, mode="norm"), atol=1e-5, rtol=1e-5
    )
    restored = skipping(features=normalized[:, 5:], mode="denorm")
    torch.testing.assert_close(restored, present, atol=1e-5, rtol=1e-5)

    empty = torch.full((1, 4, 3), torch.nan)
    skipping(features=empty, mode="norm")
    zeros = torch.zeros(1, 2, 3)
    assert torch.equal(skipping(features=zeros, mode="denorm"), zeros)
    constant = skipping(features=torch.full((1, 4, 3), 2.0), mode="norm")
    assert torch.equal(constant, torch.zeros(1, 4, 3))
    with pytest.raises(ValueError, match="skip_missing"):
        RevIN(input_channels=3, skip_missing=True, subtract_last=True)
