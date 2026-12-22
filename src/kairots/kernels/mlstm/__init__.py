"""mLSTM dispatch across optional GPU kernels and the pure-PyTorch reference."""

from __future__ import annotations

from typing import Literal

from torch import Tensor

from kairots.kernels.mlstm.mlstm_kernels_backend import (
    can_use_mlstm_kernels,
    missing_mlstm_kernels_error,
    mlstm_kernels,
    mlstm_kernels_available,
)
from kairots.kernels.mlstm.reference import parallel_mlstm

MLSTM_BACKENDS = ("auto", "pytorch", "mlstm_kernels", "triton")


def mlstm(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    backend: Literal["auto", "pytorch", "mlstm_kernels", "triton"] = "auto",
    chunk_size: int = 64,
    epsilon: float = 1e-6,
) -> Tensor:
    """Evaluate mLSTM with the selected backend, falling back to native PyTorch when needed."""
    if backend not in MLSTM_BACKENDS:
        raise ValueError(f"backend must be one of {MLSTM_BACKENDS}, got {backend!r}")
    if backend == "auto":
        if mlstm_kernels_available() and can_use_mlstm_kernels(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            chunk_size=chunk_size,
        ):
            return mlstm_kernels(
                queries=queries,
                keys=keys,
                values=values,
                input_gate=input_gate,
                forget_gate=forget_gate,
                chunk_size=chunk_size,
                epsilon=epsilon,
            )
        return parallel_mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            epsilon=epsilon,
        )
    if backend == "pytorch":
        return parallel_mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            epsilon=epsilon,
        )
    if backend == "mlstm_kernels":
        if not mlstm_kernels_available():
            raise missing_mlstm_kernels_error()
        if can_use_mlstm_kernels(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            chunk_size=chunk_size,
        ):
            return mlstm_kernels(
                queries=queries,
                keys=keys,
                values=values,
                input_gate=input_gate,
                forget_gate=forget_gate,
                chunk_size=chunk_size,
                epsilon=epsilon,
            )
        return parallel_mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            epsilon=epsilon,
        )
    raise RuntimeError("mLSTM backend 'triton' is not available in this build")
