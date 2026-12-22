"""Run the xLSTM mLSTM layer with causal convolution, headwise q/k/v projections and output gate.

Title: xLSTM: Extended Long Short-Term Memory
Authors: Beck et al.
Venue: Conference on Neural Information Processing Systems, 2024
DOI: none
Preprint: arXiv:2405.04517v2
Code: https://github.com/NX-AI/xlstm/tree/b6ef486effc85e8160604a499c004abbd225b824
ID: none
Family: Layer
Tasks: Forecasting, Classification

The paper's stabilized mLSTM recurrence (Sec. 3.2) is evaluated by `kernels/mlstm`.
The surrounding layer follows the official xLSTM code at `blocks/mlstm/layer.py:101-193` and `blocks/mlstm/cell.py:43-144` (NX-AI/xlstm@b6ef486e).
It has an up-projection to `2 * inner_width` and a causal depthwise convolution with SiLU on one half.
It adds headwise q/k/v projections, the mLSTM cell, a learnable skip from the convolved features, a SiLU output gate and a down-projection.
The cell output is normalized by a multi-head layer norm.
`projection_down` uses Wang initialization scaled by the number of blocks; all other projections use small initialization scaled by `d_model`.
"""

import math
from typing import Literal

import torch
from torch import Tensor, nn

from kairots.kernels.mlstm import mlstm
from kairots.layers.CausalConv1d import CausalConv1d
from kairots.layers.HeadwiseLinear import HeadwiseLinear
from kairots.layers.MultiHeadLayerNorm import MultiHeadLayerNorm


class _mLSTMCell(nn.Module):
    """Gate projections, mLSTM recurrence and output normalization."""

    def __init__(
        self,
        *,
        inner_width: int,
        heads: int,
        backend: Literal["auto", "pytorch", "mlstm_kernels", "triton"],
        chunk_size: int,
        epsilon: float,
    ) -> None:
        super().__init__()
        self.inner_width = inner_width
        self.heads = heads
        self.head_width = inner_width // heads
        self.backend: Literal["auto", "pytorch", "mlstm_kernels", "triton"] = backend
        self.chunk_size = chunk_size
        self.epsilon = epsilon
        self.input_gate = nn.Linear(3 * inner_width, heads)
        self.forget_gate = nn.Linear(3 * inner_width, heads)
        self.output_norm = MultiHeadLayerNorm(
            width=inner_width, heads=heads, learnable=True, bias=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.output_norm.reset_parameters()
        nn.init.zeros_(self.forget_gate.weight)
        with torch.no_grad():
            self.forget_gate.bias.copy_(torch.linspace(3.0, 6.0, self.heads))
        nn.init.zeros_(self.input_gate.weight)
        nn.init.normal_(self.input_gate.bias, mean=0.0, std=0.1)

    def forward(self, *, queries: Tensor, keys: Tensor, values: Tensor) -> Tensor:
        batch_size, steps, _ = queries.shape
        gate_input = torch.cat([queries, keys, values], dim=-1)
        query_heads = queries.reshape(
            batch_size, steps, self.heads, self.head_width
        ).transpose(1, 2)
        key_heads = keys.reshape(
            batch_size, steps, self.heads, self.head_width
        ).transpose(1, 2)
        value_heads = values.reshape(
            batch_size, steps, self.heads, self.head_width
        ).transpose(1, 2)
        input_preact = self.input_gate(gate_input).transpose(1, 2).unsqueeze(-1)
        forget_preact = self.forget_gate(gate_input).transpose(1, 2).unsqueeze(-1)
        hidden = mlstm(
            queries=query_heads,
            keys=key_heads,
            values=value_heads,
            input_gate=input_preact,
            forget_gate=forget_preact,
            backend=self.backend,
            chunk_size=self.chunk_size,
            epsilon=self.epsilon,
        )
        normalized = self.output_norm(features=hidden)
        return normalized.transpose(1, 2).reshape(batch_size, steps, self.inner_width)


class mLSTM(nn.Module):
    """xLSTM's matrix-memory layer with a causal convolution and output gate."""

    def __init__(
        self,
        *,
        d_model: int,
        heads: int,
        conv1d_kernel_size: int = 4,
        qkv_proj_blocksize: int = 4,
        proj_factor: float = 2.0,
        dropout: float = 0.0,
        bias: bool = False,
        block_count: int = 1,
        backend: Literal["auto", "pytorch", "mlstm_kernels", "triton"] = "auto",
        chunk_size: int = 64,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model < 1 or heads < 1 or d_model % heads != 0:
            raise ValueError("d_model must be a positive multiple of heads")
        if conv1d_kernel_size < 0:
            raise ValueError("conv1d_kernel_size must be non-negative")
        if qkv_proj_blocksize < 1:
            raise ValueError("qkv_proj_blocksize must be positive")
        if proj_factor <= 0:
            raise ValueError("proj_factor must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if block_count < 1:
            raise ValueError("block_count must be positive")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.d_model = d_model
        self.heads = heads
        self.head_width = d_model // heads
        self.conv1d_kernel_size = conv1d_kernel_size
        self.qkv_proj_blocksize = qkv_proj_blocksize
        self.proj_factor = proj_factor
        self.dropout_rate = dropout
        self.bias = bias
        self.block_count = block_count
        self.backend: Literal["auto", "pytorch", "mlstm_kernels", "triton"] = backend
        self.chunk_size = chunk_size
        self.epsilon = epsilon
        self.inner_width = math.ceil(proj_factor * d_model / 64) * 64
        if self.inner_width % qkv_proj_blocksize != 0:
            raise ValueError(
                f"inner width {self.inner_width} is not divisible by "
                f"qkv_proj_blocksize {qkv_proj_blocksize}"
            )
        if self.inner_width % heads != 0:
            raise ValueError(
                f"inner width {self.inner_width} is not divisible by heads {heads}"
            )

        self.projection_up = nn.Linear(d_model, 2 * self.inner_width, bias=bias)
        projection_heads = self.inner_width // qkv_proj_blocksize
        self.q_proj = HeadwiseLinear(
            heads=projection_heads,
            in_width=qkv_proj_blocksize,
            out_width=qkv_proj_blocksize,
            bias=bias,
        )
        self.k_proj = HeadwiseLinear(
            heads=projection_heads,
            in_width=qkv_proj_blocksize,
            out_width=qkv_proj_blocksize,
            bias=bias,
        )
        self.v_proj = HeadwiseLinear(
            heads=projection_heads,
            in_width=qkv_proj_blocksize,
            out_width=qkv_proj_blocksize,
            bias=bias,
        )
        self.convolution: CausalConv1d | None = (
            None
            if conv1d_kernel_size == 0
            else CausalConv1d(channels=self.inner_width, kernel_size=conv1d_kernel_size)
        )
        self.convolution_activation = nn.SiLU()
        self.cell = _mLSTMCell(
            inner_width=self.inner_width,
            heads=heads,
            backend=backend,
            chunk_size=chunk_size,
            epsilon=epsilon,
        )
        self.output_activation = nn.SiLU()
        self.learnable_skip = nn.Parameter(torch.ones(self.inner_width))
        self.projection_down = nn.Linear(self.inner_width, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        small_deviation = math.sqrt(2.0 / (5.0 * self.d_model))
        nn.init.normal_(self.projection_up.weight, mean=0.0, std=small_deviation)
        if self.projection_up.bias is not None:
            nn.init.zeros_(self.projection_up.bias)
        nn.init.normal_(
            self.projection_down.weight,
            mean=0.0,
            std=2.0 / self.block_count / math.sqrt(self.d_model),
        )
        if self.projection_down.bias is not None:
            nn.init.zeros_(self.projection_down.bias)
        nn.init.ones_(self.learnable_skip)
        for projection in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(projection.weight, mean=0.0, std=small_deviation)
            if projection.bias is not None:
                nn.init.zeros_(projection.bias)
        self.cell.reset_parameters()

    def forward(self, *, features: Tensor) -> Tensor:
        projected = self.projection_up(features)
        mlstm_features, output_features = torch.split(
            projected, split_size_or_sections=self.inner_width, dim=-1
        )
        convolved = (
            mlstm_features
            if self.convolution is None
            else self.convolution(features=mlstm_features)
        )
        convolved_features = self.convolution_activation(convolved)
        queries = self.q_proj(features=convolved_features)
        keys = self.k_proj(features=convolved_features)
        values = self.v_proj(features=mlstm_features)
        hidden = self.cell(queries=queries, keys=keys, values=values)
        skipped = hidden + self.learnable_skip * convolved_features
        gated = skipped * self.output_activation(output_features)
        return self.dropout(self.projection_down(gated))
