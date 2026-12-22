from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from kairots.layers.CausalConv1d import CausalConv1d
from kairots.layers.HeadwiseLinear import HeadwiseLinear
from kairots.layers.mLSTM import mLSTM
from kairots.layers.MultiHeadLayerNorm import MultiHeadLayerNorm
from kairots.layers.sLSTM import sLSTM


def test_headwise_linear_matches_manual_einsum() -> None:
    torch.manual_seed(0)
    layer = HeadwiseLinear(heads=2, in_width=4, out_width=6, bias=True)
    features = torch.randn(2, 5, 8)
    actual = layer(features=features)
    assert layer.bias is not None
    grouped = features.reshape(2, 5, 2, 4)
    expected = torch.einsum("...hi,hoi->...ho", grouped, layer.weight)
    expected = expected.reshape(2, 5, 12) + layer.bias
    torch.testing.assert_close(actual, expected)
    assert layer.weight.shape == (2, 6, 4)
    assert layer.bias.shape == (12,)


def test_multi_head_layer_norm_matches_group_norm() -> None:
    torch.manual_seed(1)
    layer = MultiHeadLayerNorm(width=12, heads=3, learnable=True, bias=False)
    features = torch.randn(2, 3, 5, 4)
    actual = layer(features=features)
    assert layer.weight is not None
    transposed = features.transpose(1, 2).reshape(2 * 5, 12)
    expected = nn.functional.group_norm(
        transposed,
        num_groups=3,
        weight=1.0 + layer.weight,
        bias=None,
        eps=layer.epsilon,
    )
    expected = expected.reshape(2, 5, 3, 4).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    with torch.no_grad():
        layer.weight.fill_(0.5)
    changed = layer(features=features)
    expected_changed = (
        nn.functional.group_norm(
            transposed, num_groups=3, weight=1.0 + layer.weight, bias=None
        )
        .reshape(2, 5, 3, 4)
        .transpose(1, 2)
    )
    torch.testing.assert_close(changed, expected_changed)
    plain = MultiHeadLayerNorm(width=12, heads=3, learnable=False)
    assert plain.weight is None


def test_causal_convolution_is_causal_and_zero_kernel_is_identity() -> None:
    torch.manual_seed(2)
    layer = CausalConv1d(channels=3, kernel_size=4)
    features = torch.randn(1, 7, 3)
    changed = features.clone()
    changed[:, 4:] = torch.randn(1, 3, 3)
    original_output = layer(features=features)
    changed_output = layer(features=changed)
    torch.testing.assert_close(original_output[:, :4], changed_output[:, :4])
    assert not torch.allclose(original_output[:, 4:], changed_output[:, 4:])
    identity = CausalConv1d(channels=3, kernel_size=0)
    assert identity.convolution is None
    assert torch.equal(identity(features=features), features)


def test_mlstm_layer_initialization_follows_official_code() -> None:
    layer = mLSTM(d_model=16, heads=2, conv1d_kernel_size=4)
    assert layer.inner_width == 64
    assert layer.q_proj.weight.shape == (16, 4, 4)
    assert layer.k_proj.weight.shape == (16, 4, 4)
    assert layer.v_proj.weight.shape == (16, 4, 4)
    assert layer.convolution is not None
    assert layer.convolution.convolution is not None
    assert layer.convolution.convolution.kernel_size == (4,)
    assert torch.equal(layer.learnable_skip, torch.ones(64))
    assert torch.equal(
        layer.cell.input_gate.weight, torch.zeros_like(layer.cell.input_gate.weight)
    )
    assert torch.allclose(
        layer.cell.forget_gate.bias,
        torch.linspace(3.0, 6.0, 2),
    )
    assert layer.cell.output_norm.weight is not None
    assert torch.equal(layer.cell.output_norm.weight, torch.zeros(64))
    assert layer.projection_up.weight.shape == (128, 16)
    assert layer.projection_down.weight.shape == (16, 64)


def test_mlstm_layer_limits() -> None:
    with pytest.raises(ValueError):
        mLSTM(d_model=0, heads=1)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=3)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, conv1d_kernel_size=-1)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, qkv_proj_blocksize=0)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, qkv_proj_blocksize=5)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, proj_factor=0.0)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, dropout=1.0)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, block_count=0)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, chunk_size=0)
    with pytest.raises(ValueError):
        mLSTM(d_model=16, heads=2, epsilon=0.0)


@pytest.mark.parametrize("conv1d_kernel_size", [4, 0])
def test_mlstm_layer_forward_and_backward(conv1d_kernel_size: int) -> None:
    torch.manual_seed(3)
    layer = mLSTM(d_model=16, heads=2, conv1d_kernel_size=conv1d_kernel_size).double()
    features = torch.randn(2, 9, 16, dtype=torch.float64, requires_grad=True)
    output = layer(features=features)
    assert output.shape == (2, 9, 16)
    assert torch.isfinite(output).all()
    output.pow(2).sum().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_mlstm_layer_is_causal() -> None:
    torch.manual_seed(4)
    layer = mLSTM(d_model=16, heads=2, conv1d_kernel_size=4).double().eval()
    features = torch.randn(1, 9, 16, dtype=torch.float64)
    changed = features.clone()
    changed[:, 5:] = torch.randn(1, 4, 16, dtype=torch.float64)
    with torch.no_grad():
        original_output = layer(features=features)
        changed_output = layer(features=changed)
    torch.testing.assert_close(original_output[:, :5], changed_output[:, :5])
    assert not torch.allclose(original_output[:, 5:], changed_output[:, 5:])


def test_slstm_layer_initialization_follows_official_code() -> None:
    layer = sLSTM(d_model=8, heads=2, block_index=1, block_count=3)
    ratio = 1 / 2
    positions = torch.linspace(0.0, 1.0, 4)
    expected_forget_bias = 5.0 - 12.0 * positions.pow(0.3 + 1.3 * ratio)
    assert torch.allclose(layer.bias[0, 1], expected_forget_bias)
    assert torch.allclose(layer.bias[1, 1], expected_forget_bias)
    assert torch.equal(layer.bias[:, 0], torch.zeros(2, 4))
    assert torch.equal(layer.bias[:, 2], torch.zeros(2, 4))
    assert torch.equal(layer.bias[:, 3], torch.zeros(2, 4))
    assert torch.equal(layer.recurrent_kernel, torch.zeros_like(layer.recurrent_kernel))
    assert layer.group_norm.weight is not None
    assert torch.equal(layer.group_norm.weight, torch.zeros(8))
    assert layer.input_gate.weight.shape == (2, 4, 4)
    assert layer.recurrent_kernel.shape == (2, 4, 16)
    assert layer.bias.shape == (2, 4, 4)


def test_slstm_layer_initialization_variants() -> None:
    small = sLSTM(d_model=8, heads=2, bias_init="small_init")
    assert torch.allclose(small.bias[0, 1], torch.linspace(3.0, 6.0, 4))
    assert torch.equal(small.bias[:, 0], torch.zeros(2, 4))
    zeros = sLSTM(d_model=8, heads=2, bias_init="zeros")
    assert torch.equal(zeros.bias, torch.zeros_like(zeros.bias))
    standard = sLSTM(
        d_model=8,
        heads=2,
        bias_init="standard",
        recurrent_weight_init="standard",
    )
    bound = 1.0 / math.sqrt(8)
    assert standard.recurrent_kernel.abs().max() <= bound
    assert standard.bias.abs().max() <= bound
    single_width = sLSTM(d_model=2, heads=2)
    assert torch.isfinite(single_width.bias).all()
    assert torch.allclose(single_width.bias[:, 1], torch.full((2, 1), 5.0))
    no_norm_weight = sLSTM(d_model=8, heads=2, group_norm_weight=False)
    assert no_norm_weight.group_norm.weight is None


def test_slstm_layer_limits() -> None:
    with pytest.raises(ValueError):
        sLSTM(d_model=0, heads=1)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=3)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, conv1d_kernel_size=-1)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, dropout=1.0)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, block_count=0)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, block_index=1, block_count=1)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, block_index=2, block_count=2)
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, bias_init="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, recurrent_weight_init="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sLSTM(d_model=8, heads=2, forget_gate_clip=0.0)


@pytest.mark.parametrize("conv1d_kernel_size", [4, 0])
def test_slstm_layer_forward_and_backward(conv1d_kernel_size: int) -> None:
    torch.manual_seed(5)
    layer = sLSTM(d_model=16, heads=2, conv1d_kernel_size=conv1d_kernel_size).double()
    features = torch.randn(2, 9, 16, dtype=torch.float64, requires_grad=True)
    output = layer(features=features)
    assert output.shape == (2, 9, 16)
    assert torch.isfinite(output).all()
    output.pow(2).sum().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_slstm_layer_is_causal() -> None:
    torch.manual_seed(6)
    layer = sLSTM(d_model=16, heads=2, conv1d_kernel_size=4).double().eval()
    features = torch.randn(1, 9, 16, dtype=torch.float64)
    changed = features.clone()
    changed[:, 5:] = torch.randn(1, 4, 16, dtype=torch.float64)
    with torch.no_grad():
        original_output = layer(features=features)
        changed_output = layer(features=changed)
    torch.testing.assert_close(original_output[:, :5], changed_output[:, :5])
    assert not torch.allclose(original_output[:, 5:], changed_output[:, 5:])
