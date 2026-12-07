"""Lazy JIT wrapper for the verbatim upstream RWKV-5 bfloat16 CUDA kernel."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.cpp_extension import load

from kairots.kernels import find_cuda_home, has_cuda_toolchain

_LOADED_EXTENSIONS: dict[int, Any] = {}
_LOADED_HEAD_WIDTH: int | None = None


def can_use_wkv5_cuda(*, tensor: Tensor) -> bool:
    """Return whether the verbatim `wkv5_cuda.cu` kernel supports `tensor`."""
    head_width = tensor.shape[-1]
    return (
        tensor.is_cuda
        and tensor.dtype == torch.bfloat16
        and head_width % 4 == 0
        and has_cuda_toolchain()
        and _LOADED_HEAD_WIDTH in (None, head_width)
    )


def _prepare_toolchain_environment() -> None:
    cuda_home = find_cuda_home()
    if cuda_home is None:
        raise RuntimeError("CUDA toolkit with nvcc was not found for wkv5 CUDA JIT")
    os.environ.setdefault("CUDA_HOME", cuda_home)
    bin_entries = [str(Path(cuda_home) / "bin"), str(Path(sys.executable).parent)]
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    missing = [entry for entry in bin_entries if entry not in path_parts]
    if missing:
        os.environ["PATH"] = os.pathsep.join([*missing, *path_parts])


def load_wkv5_cuda(*, head_width: int) -> Any:
    """JIT-compile and return the verbatim upstream RWKV-5 CUDA extension for `head_width`."""
    global _LOADED_HEAD_WIDTH
    if head_width < 4 or head_width % 4 != 0:
        raise ValueError(
            f"wkv5 CUDA kernel requires head_width divisible by 4, got {head_width}"
        )
    if head_width in _LOADED_EXTENSIONS:
        return _LOADED_EXTENSIONS[head_width]
    if _LOADED_HEAD_WIDTH is not None and _LOADED_HEAD_WIDTH != head_width:
        raise RuntimeError(
            "wkv5 CUDA extension is already loaded in this process for "
            f"head_width={_LOADED_HEAD_WIDTH}; cannot register TORCH_LIBRARY(wkv5) "
            f"again for head_width={head_width}"
        )
    if not has_cuda_toolchain():
        raise RuntimeError("wkv5 CUDA kernel requires nvcc, a C++ compiler, and ninja")
    _prepare_toolchain_environment()
    source_directory = Path(__file__).resolve().parent
    build_directory = Path(tempfile.gettempdir()) / f"kairots_wkv5_n{head_width}"
    build_directory.mkdir(parents=True, exist_ok=True)
    extension = load(
        name=f"kairots_wkv5_n{head_width}",
        sources=[
            str(source_directory / "wkv5_op.cpp"),
            str(source_directory / "wkv5_cuda.cu"),
        ],
        extra_cuda_cflags=[
            "-res-usage",
            "--use_fast_math",
            "-O3",
            "-Xptxas",
            "-O3",
            "--extra-device-vectorization",
            f"-D_N_={head_width}",
        ],
        build_directory=str(build_directory),
        with_cuda=True,
        verbose=False,
    )
    _LOADED_HEAD_WIDTH = head_width
    _LOADED_EXTENSIONS[head_width] = extension
    return extension


class _WKV5CudaAutograd(torch.autograd.Function):
    @staticmethod
    def forward(  # positional: torch.autograd.Function
        context: Any,
        receptance: Tensor,
        key: Tensor,
        value: Tensor,
        time_decay: Tensor,
        time_first: Tensor,
    ) -> Tensor:
        batch_size, heads, steps, head_width = receptance.shape
        channels = heads * head_width
        extension = load_wkv5_cuda(head_width=head_width)

        r_flat = (
            receptance.transpose(1, 2).contiguous().view(batch_size, steps, channels)
        )
        k_flat = key.transpose(1, 2).contiguous().view(batch_size, steps, channels)
        v_flat = value.transpose(1, 2).contiguous().view(batch_size, steps, channels)
        neg_exp_decay = (-torch.exp(time_decay.float())).contiguous()
        decay_factor = torch.exp(neg_exp_decay).contiguous()
        bonus_bf16 = time_first.to(dtype=torch.bfloat16).contiguous()
        output_flat = torch.empty(
            (batch_size, steps, channels),
            device=receptance.device,
            dtype=torch.bfloat16,
            memory_format=torch.contiguous_format,
        )
        extension.forward(
            batch_size,
            steps,
            channels,
            heads,
            r_flat,
            k_flat,
            v_flat,
            decay_factor,
            bonus_bf16,
            output_flat,
        )
        context.batch_size = batch_size
        context.steps = steps
        context.channels = channels
        context.heads = heads
        context.head_width = head_width
        context.save_for_backward(
            r_flat, k_flat, v_flat, decay_factor, neg_exp_decay, bonus_bf16
        )
        return output_flat.view(batch_size, steps, heads, head_width).transpose(1, 2)

    @staticmethod
    def backward(  # type: ignore[override] # positional: torch.autograd.Function
        context: Any, grad_output: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch_size = context.batch_size
        steps = context.steps
        channels = context.channels
        heads = context.heads
        head_width = context.head_width
        extension = load_wkv5_cuda(head_width=head_width)
        r_flat, k_flat, v_flat, decay_factor, neg_exp_decay, bonus_bf16 = (
            context.saved_tensors
        )
        gy_flat = (
            grad_output.transpose(1, 2).contiguous().view(batch_size, steps, channels)
        )
        gr_flat = torch.empty_like(r_flat)
        gk_flat = torch.empty_like(k_flat)
        gv_flat = torch.empty_like(v_flat)
        gw_flat = torch.empty(
            (batch_size, channels),
            device=grad_output.device,
            dtype=torch.bfloat16,
            memory_format=torch.contiguous_format,
        )
        gu_flat = torch.empty(
            (batch_size, channels),
            device=grad_output.device,
            dtype=torch.bfloat16,
            memory_format=torch.contiguous_format,
        )
        extension.backward(
            batch_size,
            steps,
            channels,
            heads,
            r_flat,
            k_flat,
            v_flat,
            decay_factor,
            neg_exp_decay,
            bonus_bf16,
            gy_flat,
            gr_flat,
            gk_flat,
            gv_flat,
            gw_flat,
            gu_flat,
        )
        grad_receptance = gr_flat.view(batch_size, steps, heads, head_width).transpose(
            1, 2
        )
        grad_key = gk_flat.view(batch_size, steps, heads, head_width).transpose(1, 2)
        grad_value = gv_flat.view(batch_size, steps, heads, head_width).transpose(1, 2)
        grad_decay = gw_flat.sum(dim=0).view(heads, head_width).float()
        grad_bonus = gu_flat.sum(dim=0).view(heads, head_width)
        return grad_receptance, grad_key, grad_value, grad_decay, grad_bonus


def cuda_wkv5(
    *,
    receptance: Tensor,
    key: Tensor,
    value: Tensor,
    time_decay: Tensor,
    time_first: Tensor,
) -> Tensor:
    """Compute RWKV-5 WKV via the verbatim upstream `wkv5_cuda.cu` kernel (`bfloat16`)."""
    if not receptance.is_cuda:
        raise RuntimeError("wkv5 CUDA kernel requires a CUDA tensor")
    if receptance.dtype != torch.bfloat16:
        raise RuntimeError(
            f"wkv5 CUDA kernel requires torch.bfloat16 inputs, got {receptance.dtype}"
        )
    _, heads, _, head_width = receptance.shape
    expanded_decay = time_decay.float().expand(heads, head_width)
    expanded_bonus = time_first.to(dtype=torch.bfloat16).expand(heads, head_width)
    return _WKV5CudaAutograd.apply(  # type: ignore[return-value]
        receptance, key, value, expanded_decay, expanded_bonus
    )
