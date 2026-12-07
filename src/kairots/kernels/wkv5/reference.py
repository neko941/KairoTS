"""Pure-PyTorch RWKV-5 WKV operators for CPU execution, parity, and FLOP counting."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional


def chunked_wkv(
    *,
    receptance: Tensor,
    key: Tensor,
    value: Tensor,
    time_decay: Tensor,
    time_first: Tensor,
    steps: int,
) -> Tensor:
    """Evaluate per-head WKV-5 via the official chunked parallel matrix-state algorithm."""
    batch_size, heads, _, head_width = receptance.shape
    chunk_size = 256 if steps % 256 == 0 else (128 if steps % 128 == 0 else steps)
    decay = torch.exp(-torch.exp(time_decay.float()))
    bonus = time_first.float()
    chunk_decay = decay.pow(chunk_size).view(1, heads, 1, 1).to(dtype=receptance.dtype)
    indices = (
        torch.arange(chunk_size - 1, -1, -1, device=receptance.device)
        .unsqueeze(0)
        .repeat(heads, 1)
    )
    powers = decay.repeat(1, chunk_size).pow(indices)
    key_decay = powers.view(1, heads, 1, chunk_size).to(dtype=receptance.dtype)
    state_decay = (
        powers.view(1, heads, 1, chunk_size)
        .transpose(-2, -1)
        .flip(2)
        .to(dtype=receptance.dtype)
    )
    padded = functional.pad(torch.cat((powers[:, 1:], bonus), dim=1), (0, chunk_size))
    decay_matrix = (
        torch.tile(padded, [chunk_size])[:, :-chunk_size]
        .view(-1, chunk_size, 2 * chunk_size - 1)[:, :, chunk_size - 1 :]
        .view(1, heads, chunk_size, chunk_size)
        .to(dtype=receptance.dtype)
    )

    state = torch.zeros(
        batch_size,
        heads,
        head_width,
        head_width,
        device=receptance.device,
        dtype=receptance.dtype,
    )
    chunks = []
    for chunk_start in range(0, steps, chunk_size):
        chunk_end = chunk_start + chunk_size
        chunk_r = receptance[:, :, chunk_start:chunk_end, :]
        chunk_k = key[:, :, :, chunk_start:chunk_end]
        chunk_v = value[:, :, chunk_start:chunk_end, :]
        chunks.append(
            ((chunk_r @ chunk_k) * decay_matrix) @ chunk_v
            + (chunk_r @ state) * state_decay
        )
        state = chunk_decay * state + (chunk_k * key_decay) @ chunk_v
    return torch.cat(chunks, dim=2)


def recurrent_wkv(
    *,
    receptance: Tensor,
    key: Tensor,
    value: Tensor,
    time_decay: Tensor,
    time_first: Tensor,
) -> Tensor:
    """Evaluate per-channel WKV-5 via the exact matrix-state recurrent scan."""
    batch_size, heads, steps, head_width = receptance.shape
    decay = torch.exp(-torch.exp(time_decay.float())).to(dtype=receptance.dtype)
    bonus = time_first.float().to(dtype=receptance.dtype)
    decay_column = decay.view(1, heads, head_width, 1)
    bonus_column = bonus.view(1, heads, head_width, 1)
    state = torch.zeros(
        batch_size,
        heads,
        head_width,
        head_width,
        device=receptance.device,
        dtype=receptance.dtype,
    )
    outputs = []
    for step_index in range(steps):
        step_r = receptance[:, :, step_index, :]
        step_k = key[:, :, step_index, :]
        step_v = value[:, :, step_index, :]
        outer = step_k.unsqueeze(-1) * step_v.unsqueeze(-2)
        wkv_step = state + bonus_column * outer
        outputs.append(torch.einsum("bha,bhac->bhc", step_r, wkv_step))
        state = decay_column * state + outer
    return torch.stack(outputs, dim=2)
