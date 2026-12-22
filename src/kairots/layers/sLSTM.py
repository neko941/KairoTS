"""Run the xLSTM sLSTM layer with causal convolution, headwise gates and group normalization.

Title: xLSTM: Extended Long Short-Term Memory
Authors: Beck et al.
Venue: Conference on Neural Information Processing Systems, 2024
DOI: none
Preprint: arXiv:2405.04517v2
Code: https://github.com/NX-AI/xlstm/tree/b6ef486effc85e8160604a499c004abbd225b824
ID: none
Family: Layer
Tasks: Forecasting, Classification

The stabilized sLSTM recurrence (paper Sec. 3.1) is evaluated by `kernels/slstm`.
The surrounding layer follows the official xLSTM code at `blocks/slstm/layer.py:84-154` and `blocks/slstm/cell.py:376-434` (NX-AI/xlstm@b6ef486e).
It has an optional causal depthwise convolution with SiLU on the input and forget projections.
It also has unconvolved cell and output projections, the sLSTM cell, dropout and a multi-head layer norm.
The official code names its input-gate projection `fgate` and its forget-gate projection `igate`.
This layer uses the paper's roles, so `input_gate` projects the input gate and `forget_gate` projects the forget gate.
The forget bias follows the paper's power-law curve over head widths and block depth by default.
"""

import math
from typing import Literal

import torch
from torch import Tensor, nn

from kairots.kernels.slstm import slstm
from kairots.layers.CausalConv1d import CausalConv1d
from kairots.layers.HeadwiseLinear import HeadwiseLinear
from kairots.layers.MultiHeadLayerNorm import MultiHeadLayerNorm


class sLSTM(nn.Module):
    """xLSTM's scalar-memory layer with exponential gating and memory mixing."""

    def __init__(
        self,
        *,
        d_model: int,
        heads: int,
        conv1d_kernel_size: int = 4,
        dropout: float = 0.0,
        group_norm_weight: bool = True,
        bias_init: Literal[
            "powerlaw_blockdependent", "small_init", "zeros", "standard"
        ] = "powerlaw_blockdependent",
        recurrent_weight_init: Literal["zeros", "standard"] = "zeros",
        forget_gate_clip: float | None = None,
        block_index: int = 0,
        block_count: int = 1,
        backend: Literal["auto", "pytorch", "flashrnn", "xlstm_cuda"] = "auto",
    ) -> None:
        super().__init__()
        if d_model < 1 or heads < 1 or d_model % heads != 0:
            raise ValueError("d_model must be a positive multiple of heads")
        if conv1d_kernel_size < 0:
            raise ValueError("conv1d_kernel_size must be non-negative")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if block_count < 1:
            raise ValueError("block_count must be positive")
        if block_count == 1:
            if block_index != 0:
                raise ValueError("block_index must be 0 when block_count is 1")
        elif not 0 <= block_index < block_count:
            raise ValueError("block_index must lie in [0, block_count)")
        if bias_init not in (
            "powerlaw_blockdependent",
            "small_init",
            "zeros",
            "standard",
        ):
            raise ValueError(f"unknown bias_init {bias_init!r}")
        if recurrent_weight_init not in ("zeros", "standard"):
            raise ValueError(f"unknown recurrent_weight_init {recurrent_weight_init!r}")
        if forget_gate_clip is not None and forget_gate_clip <= 0:
            raise ValueError("forget_gate_clip must be positive")
        self.d_model = d_model
        self.heads = heads
        self.head_width = d_model // heads
        self.conv1d_kernel_size = conv1d_kernel_size
        self.dropout_rate = dropout
        self.group_norm_weight = group_norm_weight
        self.bias_init = bias_init
        self.recurrent_weight_init = recurrent_weight_init
        self.forget_gate_clip = forget_gate_clip
        self.block_index = block_index
        self.block_count = block_count
        self.backend: Literal["auto", "pytorch", "flashrnn", "xlstm_cuda"] = backend

        self.convolution: CausalConv1d | None = (
            None
            if conv1d_kernel_size == 0
            else CausalConv1d(channels=d_model, kernel_size=conv1d_kernel_size)
        )
        self.convolution_activation: nn.SiLU | None = (
            None if conv1d_kernel_size == 0 else nn.SiLU()
        )
        self.input_gate = HeadwiseLinear(
            heads=heads, in_width=self.head_width, out_width=self.head_width
        )
        self.forget_gate = HeadwiseLinear(
            heads=heads, in_width=self.head_width, out_width=self.head_width
        )
        self.cell_gate = HeadwiseLinear(
            heads=heads, in_width=self.head_width, out_width=self.head_width
        )
        self.output_gate = HeadwiseLinear(
            heads=heads, in_width=self.head_width, out_width=self.head_width
        )
        self.recurrent_kernel = nn.Parameter(
            torch.empty(heads, self.head_width, 4 * self.head_width)
        )
        self.bias = nn.Parameter(torch.empty(heads, 4, self.head_width))
        self.group_norm = MultiHeadLayerNorm(
            width=d_model,
            heads=heads,
            learnable=group_norm_weight,
            bias=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        small_deviation = math.sqrt(2.0 / (5.0 * self.d_model))
        for projection in (
            self.input_gate,
            self.forget_gate,
            self.cell_gate,
            self.output_gate,
        ):
            nn.init.normal_(projection.weight, mean=0.0, std=small_deviation)
        ratio = (
            self.block_index / (self.block_count - 1) if self.block_count > 1 else 0.0
        )
        recurrent_bound = 1.0 / math.sqrt(self.d_model)
        with torch.no_grad():
            for head in range(self.heads):
                for gate_index in range(4):
                    gate_slice = slice(
                        gate_index * self.head_width,
                        (gate_index + 1) * self.head_width,
                    )
                    kernel_block = self.recurrent_kernel[head, :, gate_slice]
                    if self.recurrent_weight_init == "zeros":
                        kernel_block.zero_()
                    else:
                        kernel_block.uniform_(-recurrent_bound, recurrent_bound)
                    bias_block = self.bias[head, gate_index]
                    if self.bias_init == "powerlaw_blockdependent":
                        if gate_index == 1:
                            positions = torch.linspace(
                                0.0,
                                1.0,
                                self.head_width,
                                dtype=bias_block.dtype,
                                device=bias_block.device,
                            )
                            bias_block.copy_(
                                5.0 - 12.0 * positions.pow(0.3 + 1.3 * ratio)
                            )
                        else:
                            bias_block.zero_()
                    elif self.bias_init == "small_init":
                        if gate_index == 1:
                            bias_block.copy_(
                                torch.linspace(
                                    3.0,
                                    6.0,
                                    self.head_width,
                                    dtype=bias_block.dtype,
                                    device=bias_block.device,
                                )
                            )
                        else:
                            bias_block.zero_()
                    elif self.bias_init == "zeros":
                        bias_block.zero_()
                    else:
                        bias_block.uniform_(-recurrent_bound, recurrent_bound)
        self.group_norm.reset_parameters()

    def forward(self, *, features: Tensor) -> Tensor:
        batch_size, steps, _ = features.shape
        if self.convolution is None:
            convolved_features = features
        else:
            convolved_features = self.convolution(features=features)
            if self.convolution_activation is not None:
                convolved_features = self.convolution_activation(convolved_features)
        input_preact = self.input_gate(features=convolved_features)
        forget_preact = self.forget_gate(features=convolved_features)
        cell_preact = self.cell_gate(features=features)
        output_preact = self.output_gate(features=features)
        gates = torch.cat(
            [input_preact, forget_preact, cell_preact, output_preact], dim=-1
        )
        hidden = slstm(
            gates=gates,
            recurrent_kernel=self.recurrent_kernel,
            bias=self.bias,
            forget_gate_clip=self.forget_gate_clip,
            backend=self.backend,
        )
        dropped = self.dropout(hidden)
        normalized = self.group_norm(features=dropped)
        return normalized.transpose(1, 2).reshape(batch_size, steps, self.d_model)
