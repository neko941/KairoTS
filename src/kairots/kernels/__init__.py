"""Backend detection and dispatch helpers for optional GPU kernels."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Literal

from torch import Tensor
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

HAS_TRITON = importlib.util.find_spec("triton") is not None


def find_cuda_home() -> str | None:
    """Return a usable CUDA toolkit root directory containing `nvcc`, if present."""
    candidates = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")]
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        candidates.append(str(Path(nvcc).resolve().parent.parent))
    candidates.append("/usr/local/cuda")
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate)
        if (root / "bin" / "nvcc").is_file() or (root / "bin" / "nvcc.exe").is_file():
            return str(root)
    return None


def has_cuda_toolchain() -> bool:
    """Return whether `nvcc`, a host C++ compiler, and `ninja` are available for JIT compilation."""
    if find_cuda_home() is None:
        return False
    has_ninja = (
        shutil.which("ninja") is not None
        or (Path(sys.executable).parent / "ninja").is_file()
        or (Path(sys.executable).parent / "ninja.exe").is_file()
        or importlib.util.find_spec("ninja") is not None
    )
    if not has_ninja:
        return False
    if os.name == "nt":
        return shutil.which("cl") is not None
    return shutil.which("g++") is not None or shutil.which("clang++") is not None


def dispatch_mode_active() -> bool:
    """Return whether a PyTorch dispatch mode (such as FlopCounterMode) is active."""
    return bool(_get_current_dispatch_mode_stack())


def should_use_triton(
    *, tensor: Tensor, backend: Literal["auto", "pytorch", "triton", "cuda"] = "auto"
) -> bool:
    """Select Triton vs pure-PyTorch execution for `tensor` and `backend`."""
    if backend not in ("auto", "pytorch", "triton", "cuda"):
        raise ValueError(
            "backend must be one of ('auto', 'pytorch', 'triton', 'cuda'), "
            f"got {backend!r}"
        )
    if backend in ("pytorch", "cuda"):
        return False
    if backend == "triton":
        if not tensor.is_cuda:
            raise RuntimeError("Triton kernel backend requires a CUDA tensor")
        if not HAS_TRITON:
            raise RuntimeError("Triton kernel backend requested, but triton is missing")
        return not dispatch_mode_active()
    return tensor.is_cuda and HAS_TRITON and not dispatch_mode_active()
