"""Residual pre-LayerNorm xLSTM blocks and the widths each of their parameters reads or writes.

Title: xLSTM: Extended Long Short-Term Memory
Authors: Beck et al.
Venue: Conference on Neural Information Processing Systems, 2024
DOI: none
Preprint: arXiv:2405.04517v2
Code: https://github.com/NX-AI/xlstm/tree/b6ef486effc85e8160604a499c004abbd225b824
ID: none
Family: Layer
Tasks: Forecasting, Classification

An sLSTM block has its post up-projection feed-forward after the recurrent layer.
An mLSTM block has its pre up-projection inside the mLSTM layer (paper Sec. 4 and Fig. 3).
The official stack (`xlstm_block_stack.py`) gives its dropout and bias to the recurrent layers only.
Its feed-forward keeps no dropout and no bias.
"""

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.mLSTM import mLSTM
from kairots.layers.sLSTM import sLSTM


class xLSTMBlock(nn.Module):
    """One pre-LayerNorm residual xLSTM block, with a feed-forward only for the sLSTM cell."""

    def __init__(
        self,
        *,
        cell: Literal["sLSTM", "mLSTM"],
        d_model: int,
        d_ff: int,
        heads: int,
        conv1d_kernel_size: int,
        dropout: float,
        block_index: int,
        block_count: int,
        bias: bool = False,
        qkv_proj_blocksize: int = 4,
        proj_factor: float = 2.0,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = d_model // heads
        self.d_ff = d_ff
        self.xlstm_norm = xLSTMLayerNorm(width=d_model)
        self.feedforward_norm: xLSTMLayerNorm | None = None
        self.feedforward: _GatedFeedForward | None = None
        if cell == "sLSTM":
            self.xlstm: mLSTM | sLSTM = sLSTM(
                d_model=d_model,
                heads=heads,
                conv1d_kernel_size=conv1d_kernel_size,
                dropout=dropout,
                block_index=block_index,
                block_count=block_count,
            )
            self.feedforward_norm = xLSTMLayerNorm(width=d_model)
            self.feedforward = _GatedFeedForward(
                d_model=d_model, d_ff=d_ff, block_count=block_count
            )
        else:
            self.xlstm = mLSTM(
                d_model=d_model,
                heads=heads,
                conv1d_kernel_size=conv1d_kernel_size,
                qkv_proj_blocksize=qkv_proj_blocksize,
                proj_factor=proj_factor,
                dropout=dropout,
                bias=bias,
                block_count=block_count,
            )

    def forward(self, *, features: Tensor) -> Tensor:
        features = features + self.xlstm(features=self.xlstm_norm(features=features))
        if self.feedforward is not None and self.feedforward_norm is not None:
            features = features + self.feedforward(
                features=self.feedforward_norm(features=features)
            )
        return features

    def width_layout(self, *, parts: list[str]) -> dict[int, tuple[int, int, str, int]]:
        """{axis: (outer, inner, field, width)} of the parameter `parts`, a path inside this block."""
        heads, head_width = self.heads, self.head_width
        if parts[0] in ("xlstm_norm", "feedforward_norm"):
            return d_model_axis(axis=0, heads=heads, head_width=head_width)
        if parts[0] == "feedforward":
            return _feedforward_layout(
                parts=parts, d_ff=self.d_ff, heads=heads, head_width=head_width
            )
        if isinstance(self.xlstm, mLSTM):
            return _mlstm_layout(
                parts=parts,
                heads=heads,
                head_width=head_width,
                inner_head_width=self.xlstm.inner_width // heads,
                qkv_proj_blocksize=self.xlstm.qkv_proj_blocksize,
            )
        return _slstm_layout(parts=parts, heads=heads, head_width=head_width)


class xLSTMLayerNorm(nn.Module):
    """xLSTM LayerNorm with a zero-centered residual weight and optional bias."""

    def __init__(self, *, width: int, bias: bool = False) -> None:
        super().__init__()
        self.width = width
        self.weight = nn.Parameter(torch.zeros(width))
        self.bias = nn.Parameter(torch.zeros(width)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        return functional.layer_norm(
            features, (self.width,), 1.0 + self.weight, self.bias, 1e-5
        )


class _GatedFeedForward(nn.Module):
    """Official gated feed-forward block: expand to gate and value halves, GELU gate, contract."""

    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        block_count: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.block_count = block_count
        self.expand = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.contract = nn.Linear(d_ff, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(
            self.expand.weight,
            mean=0.0,
            std=math.sqrt(2.0 / (5.0 * self.d_model)),
        )
        nn.init.normal_(
            self.contract.weight,
            mean=0.0,
            std=2.0 / self.block_count / math.sqrt(self.d_model),
        )

    def forward(self, *, features: Tensor) -> Tensor:
        gate, values = self.expand(features).chunk(2, dim=-1)
        return self.contract(functional.gelu(gate) * values)


def d_model_axis(
    *, axis: int, heads: int, head_width: int
) -> dict[int, tuple[int, int, str, int]]:
    return {axis: (heads, 1, "d_model", head_width)}


def _feedforward_layout(
    *, parts: list[str], d_ff: int, heads: int, head_width: int
) -> dict[int, tuple[int, int, str, int]]:
    if parts[1] == "expand":
        layout = {0: (2, 1, "d_ff", d_ff)}
        if parts[-1] == "weight":
            layout[1] = (heads, 1, "d_model", head_width)
        return layout
    if parts[1] == "contract":
        layout = {0: (heads, 1, "d_model", head_width)}
        if parts[-1] == "weight":
            layout[1] = (1, 1, "d_ff", d_ff)
        return layout
    return {}


def _mlstm_layout(
    *,
    parts: list[str],
    heads: int,
    head_width: int,
    inner_head_width: int,
    qkv_proj_blocksize: int,
) -> dict[int, tuple[int, int, str, int]]:
    attribute = parts[1]
    if attribute == "projection_up":
        layout = {0: (2 * heads, 1, "inner_head_width", inner_head_width)}
        if parts[-1] == "weight":
            layout[1] = (heads, 1, "d_model", head_width)
        return layout
    if attribute == "projection_down":
        layout = {0: (heads, 1, "d_model", head_width)}
        if parts[-1] == "weight":
            layout[1] = (heads, 1, "inner_head_width", inner_head_width)
        return layout
    if attribute in ("q_proj", "k_proj", "v_proj"):
        if parts[-1] == "bias":
            return {0: (heads, 1, "inner_head_width", inner_head_width)}
        if inner_head_width % qkv_proj_blocksize == 0:
            return {
                0: (
                    heads,
                    1,
                    "qkv_projection_width",
                    inner_head_width // qkv_proj_blocksize,
                )
            }
        return {
            0: (
                1,
                1,
                "inner_projection_width",
                heads * inner_head_width // qkv_proj_blocksize,
            )
        }
    if attribute in ("convolution", "learnable_skip"):
        return {0: (heads, 1, "inner_head_width", inner_head_width)}
    if attribute == "cell":
        cell_part = parts[2]
        if cell_part in ("input_gate", "forget_gate"):
            if parts[-1] == "weight":
                return {1: (3 * heads, 1, "inner_head_width", inner_head_width)}
            return {}
        if cell_part == "output_norm":
            return {0: (heads, 1, "inner_head_width", inner_head_width)}
    return {}


def _slstm_layout(
    *, parts: list[str], heads: int, head_width: int
) -> dict[int, tuple[int, int, str, int]]:
    attribute = parts[1]
    if attribute in ("input_gate", "forget_gate", "cell_gate", "output_gate"):
        if parts[-1] == "bias":
            return {0: (heads, 1, "d_model", head_width)}
        return {
            1: (1, 1, "d_model", head_width),
            2: (1, 1, "d_model", head_width),
        }
    if attribute == "recurrent_kernel":
        return {
            1: (1, 1, "d_model", head_width),
            2: (4, 1, "d_model", head_width),
        }
    if attribute == "bias":
        return {2: (1, 1, "d_model", head_width)}
    if attribute in ("group_norm", "convolution"):
        return {0: (heads, 1, "d_model", head_width)}
    return {}
