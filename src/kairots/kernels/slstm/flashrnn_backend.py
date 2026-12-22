"""Lazy adapter for the optional FlashRNN Triton sLSTM backend."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import torch
from torch import Tensor

from kairots.kernels import HAS_TRITON, dispatch_mode_active


def flashrnn_available() -> bool:
    """Return whether the optional `flashrnn` package is installed."""
    return importlib.util.find_spec("flashrnn") is not None


def missing_flashrnn_error() -> RuntimeError:
    """Return the actionable error for a missing `flashrnn` package."""
    return RuntimeError(
        "sLSTM backend 'flashrnn' requires the optional 'flashrnn' package; "
        "install it with `pip install 'kairots[xlstm]'`."
    )


def can_use_flashrnn(
    *,
    gates: Tensor,
    recurrent_kernel: Tensor,
    bias: Tensor,
    forget_gate_clip: float | None,
) -> bool:
    """Return whether the FlashRNN Triton path accepts these tensors."""
    if (
        forget_gate_clip is not None
        or not HAS_TRITON
        or dispatch_mode_active()
        or not gates.is_cuda
        or gates.dtype not in (torch.float32, torch.bfloat16)
        or gates.ndim != 3
        or recurrent_kernel.ndim != 3
        or bias.ndim != 3
    ):
        return False
    if (
        recurrent_kernel.dtype != gates.dtype
        or bias.dtype != gates.dtype
        or not recurrent_kernel.is_cuda
        or not bias.is_cuda
        or recurrent_kernel.device != gates.device
        or bias.device != gates.device
    ):
        return False
    batch_size, steps, gate_width = gates.shape
    heads, head_width, kernel_width = recurrent_kernel.shape
    if batch_size < 1 or steps < 1 or heads < 1 or head_width < 1:
        return False
    if gate_width != 4 * heads * head_width:
        return False
    if kernel_width != 4 * head_width:
        return False
    if tuple(bias.shape) != (heads, 4, head_width):
        return False
    accepted_widths = (16, 32) if gates.dtype == torch.float32 else (16, 32, 64)
    return head_width in accepted_widths


def _load_flashrnn_function() -> Any:
    try:
        module = importlib.import_module("flashrnn")
    except ImportError as error:
        raise missing_flashrnn_error() from error
    return module.flashrnn


def flashrnn_slstm(
    *,
    gates: Tensor,
    recurrent_kernel: Tensor,
    bias: Tensor,
) -> Tensor:
    """Evaluate sLSTM with FlashRNN's Triton fused kernel."""
    kernel = _load_flashrnn_function()
    batch_size, steps, _ = gates.shape
    heads, head_width, _ = recurrent_kernel.shape
    dtype_name = "float32" if gates.dtype == torch.float32 else "bfloat16"
    gate_sequence = gates.reshape(batch_size, steps, 4, heads, head_width).contiguous()
    recurrent = (
        recurrent_kernel.reshape(heads, head_width, 4, head_width)
        .permute(2, 0, 3, 1)
        .contiguous()
    )
    biases = bias.permute(1, 0, 2).contiguous()
    hidden_states, _ = kernel(
        gate_sequence,
        recurrent,
        biases,
        function="slstm",
        backend="triton_fused",
        dtype=dtype_name,
    )
    return hidden_states[0].transpose(1, 2).contiguous()
