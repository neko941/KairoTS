"""Series decomposition of Autoformer (`series_decomp`): an edge-replicated moving average splits [B, L, D] into seasonal and trend parts."""

import torch
from torch import Tensor
from torch.nn import functional


def decompose(*, features: Tensor, kernel: int) -> tuple[Tensor, Tensor]:
    """Seasonal and trend parts of [B, L, D] along L; `kernel` is odd."""
    half = (kernel - 1) // 2
    padded = torch.cat(
        [
            features[:, :1].expand(-1, half, -1),
            features,
            features[:, -1:].expand(-1, half, -1),
        ],
        dim=1,
    )
    trend = functional.avg_pool1d(padded.transpose(1, 2), kernel_size=kernel, stride=1)
    trend = trend.transpose(1, 2)
    return features - trend, trend
