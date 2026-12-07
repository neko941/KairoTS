"""Pure-PyTorch Mamba2 selective scan reference for CPU fallback and FLOP counting."""

from __future__ import annotations

import torch
from torch import Tensor


def selective_scan_reference(
    *, values: Tensor, dt: Tensor, decay: Tensor, b: Tensor, c: Tensor
) -> Tensor:
    """h_t = exp(decay_t) h_{t-1} + dt_t B_t v_t, y_t = C_t h_t, evaluated as y = (L * C B^T) (dt v)."""
    cumulative = decay.cumsum(dim=1).transpose(1, 2)
    length = values.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool, device=values.device).tril()
    gaps = (cumulative[..., :, None] - cumulative[..., None, :]).masked_fill(
        ~causal, -torch.inf
    )
    weights = gaps.exp() * torch.einsum("bln,bsn->bls", c, b)[:, None]
    return torch.einsum("bhls,bshp->blhp", weights, values * dt[..., None])
