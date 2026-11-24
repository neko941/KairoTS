"""Helpers shared by the sample-mixing augmentations."""

import torch
from torch import Tensor


def beta_sample(*, alpha: float, beta: float, generator: torch.Generator) -> Tensor:
    standard_gamma = getattr(torch, "_standard_gamma")
    first = standard_gamma(torch.tensor([alpha]), generator=generator)
    second = standard_gamma(torch.tensor([beta]), generator=generator)
    return (first / (first + second)).squeeze(0)


def paired_indices(*, batch_x: Tensor, generator: torch.Generator) -> Tensor:
    return torch.randperm(batch_x.shape[0], generator=generator).to(batch_x.device)


def vertical_flip(*, batch_x: Tensor) -> Tensor:
    return 2 * torch.nanmean(batch_x, dim=-2, keepdim=True) - batch_x


def noise_module(
    *, batch_x: Tensor, scale: float, generator: torch.Generator
) -> Tensor:
    mean = torch.nanmean(batch_x, dim=1, keepdim=True)
    valid = torch.isfinite(batch_x)
    count = valid.sum(dim=1, keepdim=True)
    squared = torch.where(valid, (batch_x - mean).square(), 0).sum(dim=1, keepdim=True)
    standard_deviation = (squared / (count - 1).clamp_min(1)).sqrt()
    mean_standard_deviation = torch.nanmean(standard_deviation, dim=0, keepdim=True)
    mean_standard_deviation = torch.nan_to_num(mean_standard_deviation)
    noise = torch.randn(
        (1, batch_x.shape[1], batch_x.shape[2]), generator=generator
    ).to(device=batch_x.device, dtype=batch_x.dtype)
    return batch_x + scale * mean_standard_deviation * noise
