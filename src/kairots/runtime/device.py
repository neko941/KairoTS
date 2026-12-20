"""Choose a worker/evaluation device from the resolved executor policy.

Central dispatch means every caller asks here once.
``auto`` resolves cuda > mps > cpu.
Ray cannot schedule MPS as a GPU resource.
Ray workers run with ``num_gpus=0`` and select MPS in-process here.
MPS has no float64.
Modules and batches moved to MPS are cast to float32.
Analytic float64 strategies lose that precision on MPS.
Use cpu for exact float64.
Float64 metrics run on CPU tensors.
"""

from typing import Any

import torch
from torch import Tensor, nn


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def execution_device(*, policy: str, remote: bool, num_gpus: float) -> torch.device:
    if policy == "cpu":
        return torch.device("cpu")
    if policy == "mps":
        if mps_available():
            return torch.device("mps")
        raise RuntimeError("MPS was requested but is unavailable in this worker")
    if policy == "multi_cuda":
        # Under Ray each worker sees only the GPU it holds, as device 0.
        return torch.device("cuda", 0)
    if policy == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA was requested but is unavailable in this worker")
    # auto: a remote worker only uses CUDA when Ray allocated a GPU to it;
    # MPS has no allocation concept (single machine), so it is always usable.
    allocated = not remote or num_gpus > 0
    if allocated and torch.cuda.is_available():
        return torch.device("cuda")
    if remote and num_gpus > 0:
        raise RuntimeError("CUDA was requested but is unavailable in this worker")
    if mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def splits_batches(*, runtime: Any) -> bool:
    """Whether `multi_cuda` splits each batch across the visible GPUs in one process.

    That is the Serial executor's mode; Ray instead gives each worker its own GPU and runs clients in parallel."""
    from kairots.registry import info

    if getattr(runtime, "device", "") != "multi_cuda":
        return False
    name = getattr(runtime, "name", "Serial")
    return not info(category="runtime/executors", name=name).get("REMOTE", False)


def gpu_share(*, visible: int, workers: int, requested: float) -> float:
    """GPUs each Ray worker holds under `multi_cuda`.

    An explicit `num_gpus` wins; otherwise the visible GPUs are shared evenly, at most one per worker."""
    if requested > 0:
        return requested
    return min(1.0, visible / workers)


def synchronize(*, device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def move_module(*, module: nn.Module, device: torch.device) -> nn.Module:
    """Move a module to ``device``; MPS casts float64 parameters to float32."""
    if device.type == "mps":
        return module.to(device=device, dtype=torch.float32)
    return module.to(device)


def move_tensor(
    *, tensor: Tensor, device: torch.device, non_blocking: bool = False
) -> Tensor:
    """Move a tensor to ``device``; MPS casts float64 to float32."""
    if device.type == "mps" and tensor.dtype == torch.float64:
        tensor = tensor.float()
    return tensor.to(device=device, non_blocking=non_blocking and device.type == "cuda")
