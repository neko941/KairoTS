"""Lazy adapter for the optional xlstm CUDA sLSTM backend."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import torch
from torch import Tensor
from torch.func import functional_call

from kairots.kernels import dispatch_mode_active, has_cuda_toolchain


def xlstm_available() -> bool:
    """Return whether the optional `xlstm` package is installed."""
    return importlib.util.find_spec("xlstm") is not None


def missing_xlstm_error() -> RuntimeError:
    """Return the actionable error for a missing `xlstm` package."""
    return RuntimeError(
        "sLSTM backend 'xlstm_cuda' requires the optional 'xlstm' package; "
        "install it with `pip install 'kairots[xlstm]'`."
    )


def can_use_xlstm_cuda(
    *,
    gates: Tensor,
    recurrent_kernel: Tensor,
    bias: Tensor,
    forget_gate_clip: float | None,
) -> bool:
    """Return whether the xlstm CUDA path accepts these tensors."""
    if (
        forget_gate_clip is not None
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
    return tuple(bias.shape) == (heads, 4, head_width)


def require_xlstm_cuda_environment(*, tensor: Tensor) -> None:
    """Raise a clear error when the CUDA device or JIT toolchain cannot run xlstm."""
    if not tensor.is_cuda:
        return
    major, _ = torch.cuda.get_device_capability(tensor.device)
    if major < 8:
        raise RuntimeError(
            "sLSTM backend 'xlstm_cuda' requires a CUDA GPU with compute "
            "capability 8.0 or newer."
        )
    if not has_cuda_toolchain():
        raise RuntimeError(
            "sLSTM backend 'xlstm_cuda' requires nvcc, a C++ compiler, and ninja."
        )


def _load_cell_classes() -> tuple[Any, Any]:
    try:
        module = importlib.import_module("xlstm.blocks.slstm.cell")
    except ImportError as error:
        raise missing_xlstm_error() from error
    return module.sLSTMCell, module.sLSTMCellConfig


def prepare_xlstm_cuda_parameters(
    *, recurrent_kernel: Tensor, bias: Tensor
) -> tuple[Tensor, Tensor]:
    """Map KairoTS sLSTM weights to the xlstm CUDA cell parameter layout."""
    return (
        recurrent_kernel.contiguous(),
        bias.reshape(-1).to(dtype=torch.float32).contiguous(),
    )


def xlstm_cuda_slstm(
    *,
    gates: Tensor,
    recurrent_kernel: Tensor,
    bias: Tensor,
) -> Tensor:
    """Evaluate sLSTM with the xlstm CUDA cell while keeping KairoTS parameters."""
    cell_class, config_class = _load_cell_classes()
    batch_size, _, _ = gates.shape
    heads, head_width, _ = recurrent_kernel.shape
    hidden_width = heads * head_width
    dtype_name = "float32" if gates.dtype == torch.float32 else "bfloat16"
    config = config_class(
        hidden_width,
        heads,
        backend="cuda",
        function="slstm",
        bias_init="zeros",
        recurrent_weight_init="zeros",
        dtype=dtype_name,
        dtype_b="float32",
        batch_size=batch_size,
        enable_automatic_mixed_precision=True,
    )
    cell = cell_class(config)
    cell_kernel, cell_bias = prepare_xlstm_cuda_parameters(
        recurrent_kernel=recurrent_kernel, bias=bias
    )
    output, _ = functional_call(
        cell,
        {"_recurrent_kernel_": cell_kernel, "_bias_": cell_bias},
        (gates.contiguous(),),
    )
    return output.contiguous()
