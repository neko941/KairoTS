"""Copy the weights of the `xlstm` package's block stack into KairoTS's `xLSTMBlock`s."""

from __future__ import annotations

import importlib
from typing import Any

import torch


def _copy(*, ours: Any, theirs: Any) -> None:
    ours.weight.copy_(theirs.weight)
    assert (ours.bias is None) == (theirs.bias is None)
    if ours.bias is not None:
        ours.bias.copy_(theirs.bias)


@torch.no_grad()
def copy_upstream_blocks(*, ours: Any, upstream: Any) -> None:
    for our_block, their_block in zip(ours, upstream, strict=True):
        our_block.xlstm_norm.weight.copy_(their_block.xlstm_norm.weight)
        layer, theirs = our_block.xlstm, their_block.xlstm
        if layer.convolution is not None:
            _copy(ours=layer.convolution.convolution, theirs=theirs.conv1d.conv)
        if hasattr(theirs, "proj_up"):
            _copy(ours=layer.projection_up, theirs=theirs.proj_up)
            _copy(ours=layer.projection_down, theirs=theirs.proj_down)
            layer.learnable_skip.copy_(theirs.learnable_skip)
            for name in ("q_proj", "k_proj", "v_proj"):
                _copy(ours=getattr(layer, name), theirs=getattr(theirs, name))
            _copy(ours=layer.cell.input_gate, theirs=theirs.mlstm_cell.igate)
            _copy(ours=layer.cell.forget_gate, theirs=theirs.mlstm_cell.fgate)
            layer.cell.output_norm.weight.copy_(theirs.mlstm_cell.outnorm.weight)
            continue
        # Upstream's layer names its input gate `fgate` and its forget gate `igate`.
        layer.input_gate.weight.copy_(theirs.fgate.weight)
        layer.forget_gate.weight.copy_(theirs.igate.weight)
        layer.cell_gate.weight.copy_(theirs.zgate.weight)
        layer.output_gate.weight.copy_(theirs.ogate.weight)
        cell = theirs.slstm_cell
        kernel = cell._recurrent_kernel_int2ext(cell._recurrent_kernel_)
        layer.recurrent_kernel.copy_(kernel.reshape(layer.recurrent_kernel.shape))
        layer.bias.copy_(cell._bias_int2ext(cell._bias_))
        layer.group_norm.weight.copy_(theirs.group_norm.weight)
        our_block.feedforward_norm.weight.copy_(their_block.ffn_norm.weight)
        _copy(ours=our_block.feedforward.expand, theirs=their_block.ffn.proj_up)
        _copy(ours=our_block.feedforward.contract, theirs=their_block.ffn.proj_down)


def upstream_stack(
    *,
    cell: str,
    width: int,
    length: int,
    blocks: int,
    heads: int,
    conv1d_kernel_size: int,
    bias: bool = False,
) -> Any:
    """The official `xLSTMBlockStack` of one cell type, as the time-series papers build it."""
    package: Any = importlib.import_module("xlstm")

    slstm = package.sLSTMBlockConfig(
        slstm=package.sLSTMLayerConfig(
            num_heads=heads, conv1d_kernel_size=conv1d_kernel_size, backend="vanilla"
        )
    )
    return package.xLSTMBlockStack(
        package.xLSTMBlockStackConfig(
            mlstm_block=package.mLSTMBlockConfig() if cell == "mLSTM" else None,
            slstm_block=slstm if cell == "sLSTM" else None,
            num_blocks=blocks,
            embedding_dim=width,
            add_post_blocks_norm=True,
            dropout=0.0,
            bias=bias,
            slstm_at="all" if cell == "sLSTM" else [],
            context_length=length,
        )
    ).eval()
