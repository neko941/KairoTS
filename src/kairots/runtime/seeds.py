"""Stable seed derivation from logical experiment identities."""

import hashlib
import os
import warnings

import torch


def derive_seed(
    *, seed: int, current_iteration: int, client_id: int, operation: str
) -> int:
    payload = f"{seed}:{current_iteration}:{client_id}:{operation}".encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "little")


def configure_determinism(*, deterministic: bool) -> None:
    """Make torch kernels reproducible; call in every process before CUDA work."""
    if deterministic:
        # cuBLAS needs a fixed workspace for deterministic matmuls (CUDA >= 10.2).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    backend = getattr(torch.backends, "mps", None)
    if deterministic and backend is not None and backend.is_available():
        # Some MPS ops have no deterministic kernel and raise; warn instead
        # of crashing a macOS run. CUDA determinism is unaffected (no MPS there).
        warnings.warn(
            "deterministic algorithms are warn-only on MPS; "
            "some ops may not be bitwise reproducible",
            stacklevel=2,
        )
        torch.use_deterministic_algorithms(mode=True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(mode=deterministic)
    torch.backends.cudnn.deterministic = deterministic
