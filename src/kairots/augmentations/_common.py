"""Tensor operations shared by time-series augmentations."""

import torch
from torch import Tensor
from torch.nn import functional as nn_functional


def resize_sequence(*, batch_x: Tensor, length: int) -> Tensor:
    return nn_functional.interpolate(
        batch_x.transpose(1, 2), size=length, mode="linear", align_corners=True
    ).transpose(1, 2)


def sample_positions(*, values: Tensor, positions: Tensor) -> Tensor:
    lower = positions.floor().long().clamp(0, values.shape[1] - 1)
    upper = (lower + 1).clamp(max=values.shape[1] - 1)
    fraction = (positions - lower).unsqueeze(-1)
    first = values.gather(1, lower.unsqueeze(-1).expand(-1, -1, values.shape[2]))
    second = values.gather(1, upper.unsqueeze(-1).expand(-1, -1, values.shape[2]))
    return first + fraction * (second - first)


def randn(
    *, shape: tuple[int, ...], batch_x: Tensor, generator: torch.Generator
) -> Tensor:
    return torch.randn(shape, generator=generator).to(
        device=batch_x.device, dtype=batch_x.dtype
    )
