"""sLSTM dispatch across optional GPU kernels and the pure-PyTorch reference."""

from __future__ import annotations

from typing import Literal

from torch import Tensor

from kairots.kernels.slstm.flashrnn_backend import (
    can_use_flashrnn,
    flashrnn_available,
    flashrnn_slstm,
    missing_flashrnn_error,
)
from kairots.kernels.slstm.reference import slstm_reference
from kairots.kernels.slstm.xlstm_backend import (
    can_use_xlstm_cuda,
    missing_xlstm_error,
    require_xlstm_cuda_environment,
    xlstm_available,
    xlstm_cuda_slstm,
)

SLSTM_BACKENDS = ("auto", "pytorch", "flashrnn", "xlstm_cuda")


def slstm(
    *,
    gates: Tensor,
    recurrent_kernel: Tensor,
    bias: Tensor,
    forget_gate_clip: float | None = None,
    backend: Literal["auto", "pytorch", "flashrnn", "xlstm_cuda"] = "auto",
) -> Tensor:
    """Evaluate sLSTM with the selected backend, falling back to native PyTorch when needed."""
    if backend not in SLSTM_BACKENDS:
        raise ValueError(f"backend must be one of {SLSTM_BACKENDS}, got {backend!r}")
    if backend == "auto":
        if flashrnn_available() and can_use_flashrnn(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=forget_gate_clip,
        ):
            return flashrnn_slstm(
                gates=gates,
                recurrent_kernel=recurrent_kernel,
                bias=bias,
            )
        return slstm_reference(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=forget_gate_clip,
        )
    if backend == "pytorch":
        return slstm_reference(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=forget_gate_clip,
        )
    if backend == "flashrnn":
        if not flashrnn_available():
            raise missing_flashrnn_error()
        if can_use_flashrnn(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=forget_gate_clip,
        ):
            return flashrnn_slstm(
                gates=gates,
                recurrent_kernel=recurrent_kernel,
                bias=bias,
            )
        return slstm_reference(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=forget_gate_clip,
        )
    if not xlstm_available():
        raise missing_xlstm_error()
    if can_use_xlstm_cuda(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        forget_gate_clip=forget_gate_clip,
    ):
        require_xlstm_cuda_environment(tensor=gates)
        return xlstm_cuda_slstm(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
        )
    return slstm_reference(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        forget_gate_clip=forget_gate_clip,
    )
