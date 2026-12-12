"""RWKV-5 WKV operator dispatch across verbatim CUDA, Triton GPU, and PyTorch reference."""

from __future__ import annotations

from typing import Literal

from torch import Tensor

from kairots.kernels import (
    dispatch_mode_active,
    should_use_triton,
)
from kairots.kernels.wkv5.cuda_kernel import can_use_wkv5_cuda, cuda_wkv5
from kairots.kernels.wkv5.reference import chunked_wkv, recurrent_wkv


def wkv5(
    *,
    receptance: Tensor,
    key: Tensor,
    value: Tensor,
    time_decay: Tensor,
    time_first: Tensor,
    reference: Literal["code", "paper"] = "code",
    backend: Literal["auto", "pytorch", "triton", "cuda"] = "auto",
) -> Tensor:
    """Evaluate RWKV-5 WKV using CUDA or Triton on GPU when enabled, else pure PyTorch."""
    if backend not in ("auto", "pytorch", "triton", "cuda"):
        raise ValueError(
            "backend must be one of ('auto', 'pytorch', 'triton', 'cuda'), "
            f"got {backend!r}"
        )
    if backend == "cuda" and not dispatch_mode_active():
        return cuda_wkv5(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
        )
    if (
        backend == "auto"
        and not dispatch_mode_active()
        and can_use_wkv5_cuda(tensor=receptance)
    ):
        return cuda_wkv5(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
        )
    if should_use_triton(tensor=receptance, backend=backend):
        from kairots.kernels.wkv5.triton_kernel import triton_wkv5

        return triton_wkv5(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
        )
    if reference == "paper":
        return recurrent_wkv(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
        )
    return chunked_wkv(
        receptance=receptance,
        key=key.transpose(-2, -1),
        value=value,
        time_decay=time_decay,
        time_first=time_first,
        steps=receptance.shape[2],
    )
