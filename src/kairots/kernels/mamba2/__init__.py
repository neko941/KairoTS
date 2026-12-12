"""Mamba2 selective scan dispatch across Triton GPU and pure-PyTorch reference."""

from __future__ import annotations

from typing import Literal

from torch import Tensor

from kairots.kernels import should_use_triton
from kairots.kernels.mamba2.reference import selective_scan_reference


def selective_scan(
    *,
    values: Tensor,
    dt: Tensor,
    decay: Tensor,
    b: Tensor,
    c: Tensor,
    backend: Literal["auto", "pytorch", "triton"] = "auto",
) -> Tensor:
    """Evaluate Mamba2 selective scan using Triton on CUDA when enabled, else pure PyTorch."""
    if backend not in ("auto", "pytorch", "triton"):
        raise ValueError(
            f"backend must be one of ('auto', 'pytorch', 'triton'), got {backend!r}"
        )
    if should_use_triton(tensor=values, backend=backend):
        from kairots.kernels.mamba2.triton_kernel import triton_selective_scan

        return triton_selective_scan(
            values=values,
            dt=dt,
            decay=decay,
            b=b,
            c=c,
        )
    return selective_scan_reference(
        values=values,
        dt=dt,
        decay=decay,
        b=b,
        c=c,
    )
