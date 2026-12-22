"""Lazy adapter for the optional `mlstm_kernels` Triton mLSTM backend.

Uses IEEE float32 dot products unless `TRITON_F32_DEFAULT` is already set.
The upstream Triton backward omits normalizer-state gradients, which cancel after the layer normalization.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from typing import Any

import torch
from torch import Tensor

from kairots.kernels import HAS_TRITON, dispatch_mode_active


def mlstm_kernels_available() -> bool:
    """Return whether the optional `mlstm_kernels` package is installed."""
    return importlib.util.find_spec("mlstm_kernels") is not None


def missing_mlstm_kernels_error() -> RuntimeError:
    """Return the actionable error for a missing `mlstm_kernels` package."""
    return RuntimeError(
        "mLSTM backend 'mlstm_kernels' requires the optional 'mlstm_kernels' "
        "package; install it with `pip install 'kairots[xlstm]'`."
    )


def can_use_mlstm_kernels(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    chunk_size: int,
) -> bool:
    """Return whether the `mlstm_kernels` Triton path accepts these tensors."""
    if (
        not HAS_TRITON
        or dispatch_mode_active()
        or not queries.is_cuda
        or queries.dtype != torch.float32
        or queries.ndim != 4
        or chunk_size < 16
    ):
        return False
    if keys.shape != queries.shape or values.shape != queries.shape:
        return False
    if (
        keys.dtype != queries.dtype
        or values.dtype != queries.dtype
        or keys.device != queries.device
        or values.device != queries.device
    ):
        return False
    batch_size, heads, steps, head_width = queries.shape
    if steps < 16 or steps & (steps - 1) != 0 or head_width < 16:
        return False
    # The upstream backward kernel faults on 32 steps with heads of width 64.
    if steps < head_width:
        return False
    if input_gate.dtype != queries.dtype or forget_gate.dtype != queries.dtype:
        return False
    if input_gate.device != queries.device or forget_gate.device != queries.device:
        return False
    for gate in (input_gate, forget_gate):
        if gate.dim() == 3:
            expected_shape: tuple[int, ...] = (batch_size, heads, steps)
        elif gate.dim() == 4:
            expected_shape = (batch_size, heads, steps, 1)
        else:
            return False
        if tuple(gate.shape) != expected_shape:
            return False
    return True


def _load_backend_module() -> Any:
    os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
    try:
        return importlib.import_module("mlstm_kernels.torch.backend_module")
    except ImportError as error:
        raise missing_mlstm_kernels_error() from error


def mlstm_kernels(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    chunk_size: int,
    epsilon: float,
) -> Tensor:
    """Evaluate mLSTM with `mlstm_kernels`'s Triton chunkwise backend."""
    module = _load_backend_module()
    batch_size, heads, steps, _ = queries.shape
    input_sequence = input_gate.reshape(batch_size, heads, steps).contiguous()
    forget_sequence = forget_gate.reshape(batch_size, heads, steps).contiguous()
    config = module.mLSTMBackendConfig(
        chunkwise_kernel="chunkwise--triton_xl_chunk",
        mode="train",
        chunk_size=chunk_size,
        eps=epsilon,
        autocast_kernel_dtype="float32",
        return_last_states=False,
    )
    backend = module.mLSTMBackend(config=config)
    return backend(
        queries.contiguous(),
        keys.contiguous(),
        values.contiguous(),
        input_sequence,
        forget_sequence,
    )
