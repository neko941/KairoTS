"""Triton GPU kernels and autograd wrapper for RWKV-5 WKV recurrence."""
# pyright: reportMissingImports=false, reportIndexIssue=false

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _wkv5_forward_kernel(
    receptance_pointer,
    key_pointer,
    value_pointer,
    decay_pointer,
    bonus_pointer,
    output_pointer,
    steps,
    heads,
    head_width,
    total_bh,
    block_row: tl.constexpr,
    block_col: tl.constexpr,
):
    bh_index = tl.program_id(0)
    row_tile = tl.program_id(1)
    col_tile = tl.program_id(2)
    head_index = bh_index % heads

    row_offsets = row_tile * block_row + tl.arange(0, block_row)
    col_offsets = col_tile * block_col + tl.arange(0, block_col)
    row_mask = row_offsets < head_width
    col_mask = col_offsets < head_width

    decay_values = tl.load(
        decay_pointer + head_index * head_width + row_offsets,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)
    bonus_values = tl.load(
        bonus_pointer + head_index * head_width + row_offsets,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)

    state = tl.zeros((block_row, block_col), dtype=tl.float32)
    row_stride = head_width
    tile_stride = total_bh * steps * head_width
    bh_base = bh_index * steps * row_stride

    for step in range(0, steps):
        step_base = bh_base + step * row_stride
        step_r = tl.load(
            receptance_pointer + step_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        step_k = tl.load(
            key_pointer + step_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        step_v = tl.load(
            value_pointer + step_base + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)

        outer = step_k[:, None] * step_v[None, :]
        wkv_tile = state + bonus_values[:, None] * outer
        partial_output = tl.sum(step_r[:, None] * wkv_tile, axis=0)
        output_offset = row_tile * tile_stride + step_base + col_offsets
        tl.store(output_pointer + output_offset, partial_output, mask=col_mask)
        state = decay_values[:, None] * state + outer


@triton.jit
def _wkv5_backward_kernel(
    receptance_pointer,
    key_pointer,
    value_pointer,
    decay_pointer,
    bonus_pointer,
    grad_output_pointer,
    grad_receptance_pointer,
    grad_key_pointer,
    grad_value_pointer,
    grad_decay_pointer,
    grad_bonus_pointer,
    steps,
    heads,
    head_width,
    total_bh,
    block_row: tl.constexpr,
    block_col: tl.constexpr,
):
    bh_index = tl.program_id(0)
    row_tile = tl.program_id(1)
    col_tile = tl.program_id(2)
    head_index = bh_index % heads

    row_offsets = row_tile * block_row + tl.arange(0, block_row)
    col_offsets = col_tile * block_col + tl.arange(0, block_col)
    row_mask = row_offsets < head_width
    col_mask = col_offsets < head_width

    decay_values = tl.load(
        decay_pointer + head_index * head_width + row_offsets,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)
    bonus_values = tl.load(
        bonus_pointer + head_index * head_width + row_offsets,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)

    state = tl.zeros((block_row, block_col), dtype=tl.float32)
    decay_state = tl.zeros((block_row, block_col), dtype=tl.float32)
    grad_bonus_acc = tl.zeros((block_row,), dtype=tl.float32)
    grad_decay_acc = tl.zeros((block_row,), dtype=tl.float32)

    row_stride = head_width
    bh_base = bh_index * steps * row_stride
    tile_stride = total_bh * steps * head_width

    for step in range(0, steps):
        step_base = bh_base + step * row_stride
        step_r = tl.load(
            receptance_pointer + step_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        step_k = tl.load(
            key_pointer + step_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        step_v = tl.load(
            value_pointer + step_base + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)
        step_grad_output = tl.load(
            grad_output_pointer + step_base + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)

        outer = step_k[:, None] * step_v[None, :]
        wkv_tile = state + bonus_values[:, None] * outer
        grad_r_partial = tl.sum(wkv_tile * step_grad_output[None, :], axis=1)
        tl.store(
            grad_receptance_pointer + col_tile * tile_stride + step_base + row_offsets,
            grad_r_partial,
            mask=row_mask,
        )

        v_dot_gy = tl.sum(step_v * step_grad_output)
        grad_bonus_acc += step_r * step_k * v_dot_gy
        grad_decay_acc += step_r * tl.sum(
            decay_state * step_grad_output[None, :], axis=1
        )

        decay_state = state + decay_values[:, None] * decay_state
        state = decay_values[:, None] * state + outer

    param_base = (col_tile * total_bh + bh_index) * head_width + row_offsets
    tl.store(grad_bonus_pointer + param_base, grad_bonus_acc, mask=row_mask)
    tl.store(grad_decay_pointer + param_base, grad_decay_acc, mask=row_mask)

    grad_state = tl.zeros((block_row, block_col), dtype=tl.float32)
    for reverse_offset in range(0, steps):
        step = steps - 1 - reverse_offset
        step_base = bh_base + step * row_stride
        step_r = tl.load(
            receptance_pointer + step_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        step_k = tl.load(
            key_pointer + step_base + row_offsets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        step_v = tl.load(
            value_pointer + step_base + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)
        step_grad_output = tl.load(
            grad_output_pointer + step_base + col_offsets,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)

        r_outer_gy = step_r[:, None] * step_grad_output[None, :]
        combined = bonus_values[:, None] * r_outer_gy + grad_state
        grad_k_partial = tl.sum(combined * step_v[None, :], axis=1)
        grad_v_partial = tl.sum(combined * step_k[:, None], axis=0)

        tl.store(
            grad_key_pointer + col_tile * tile_stride + step_base + row_offsets,
            grad_k_partial,
            mask=row_mask,
        )
        tl.store(
            grad_value_pointer + row_tile * tile_stride + step_base + col_offsets,
            grad_v_partial,
            mask=col_mask,
        )
        grad_state = decay_values[:, None] * grad_state + r_outer_gy


def _tile_sizes(*, head_width: int) -> tuple[int, int, int, int]:
    block_row = min(64, max(16, int(triton.next_power_of_2(head_width))))
    block_col = block_row
    row_tiles = (head_width + block_row - 1) // block_row
    col_tiles = (head_width + block_col - 1) // block_col
    return block_row, block_col, row_tiles, col_tiles


class _WKV5Autograd(torch.autograd.Function):
    @staticmethod
    def forward(  # positional: torch.autograd.Function
        context: Any,
        receptance: Tensor,
        key: Tensor,
        value: Tensor,
        decay: Tensor,
        bonus: Tensor,
    ) -> Tensor:
        batch_size, heads, steps, head_width = receptance.shape
        total_bh = batch_size * heads
        receptance_c = receptance.contiguous()
        key_c = key.contiguous()
        value_c = value.contiguous()
        decay_c = decay.float().contiguous()
        bonus_c = bonus.float().contiguous()

        block_row, block_col, row_tiles, col_tiles = _tile_sizes(head_width=head_width)
        partial_output = torch.empty(
            (row_tiles, batch_size, heads, steps, head_width),
            device=receptance.device,
            dtype=torch.float32,
        )
        _wkv5_forward_kernel[(total_bh, row_tiles, col_tiles)](
            receptance_c,
            key_c,
            value_c,
            decay_c,
            bonus_c,
            partial_output,
            steps,
            heads,
            head_width,
            total_bh,
            block_row=tl.constexpr(block_row),
            block_col=tl.constexpr(block_col),
        )
        output = (
            partial_output.squeeze(0) if row_tiles == 1 else partial_output.sum(dim=0)
        )
        context.save_for_backward(receptance_c, key_c, value_c, decay_c, bonus_c)
        return output.to(dtype=receptance.dtype)

    @staticmethod
    def backward(  # type: ignore[override] # positional: torch.autograd.Function
        context: Any, grad_output: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        receptance_c, key_c, value_c, decay_c, bonus_c = context.saved_tensors
        batch_size, heads, steps, head_width = receptance_c.shape
        total_bh = batch_size * heads
        grad_output_c = grad_output.contiguous()
        block_row, block_col, row_tiles, col_tiles = _tile_sizes(head_width=head_width)

        grad_r_partial = torch.empty(
            (col_tiles, batch_size, heads, steps, head_width),
            device=receptance_c.device,
            dtype=torch.float32,
        )
        grad_k_partial = torch.empty(
            (col_tiles, batch_size, heads, steps, head_width),
            device=receptance_c.device,
            dtype=torch.float32,
        )
        grad_v_partial = torch.empty(
            (row_tiles, batch_size, heads, steps, head_width),
            device=receptance_c.device,
            dtype=torch.float32,
        )
        grad_decay_partial = torch.empty(
            (col_tiles, batch_size, heads, head_width),
            device=receptance_c.device,
            dtype=torch.float32,
        )
        grad_bonus_partial = torch.empty(
            (col_tiles, batch_size, heads, head_width),
            device=receptance_c.device,
            dtype=torch.float32,
        )

        _wkv5_backward_kernel[(total_bh, row_tiles, col_tiles)](
            receptance_c,
            key_c,
            value_c,
            decay_c,
            bonus_c,
            grad_output_c,
            grad_r_partial,
            grad_k_partial,
            grad_v_partial,
            grad_decay_partial,
            grad_bonus_partial,
            steps,
            heads,
            head_width,
            total_bh,
            block_row=tl.constexpr(block_row),
            block_col=tl.constexpr(block_col),
        )

        grad_receptance = (
            grad_r_partial.squeeze(0) if col_tiles == 1 else grad_r_partial.sum(dim=0)
        )
        grad_key = (
            grad_k_partial.squeeze(0) if col_tiles == 1 else grad_k_partial.sum(dim=0)
        )
        grad_value = (
            grad_v_partial.squeeze(0) if row_tiles == 1 else grad_v_partial.sum(dim=0)
        )
        grad_decay = grad_decay_partial.sum(dim=(0, 1))
        grad_bonus = grad_bonus_partial.sum(dim=(0, 1))

        return (
            grad_receptance.to(dtype=receptance_c.dtype),
            grad_key.to(dtype=key_c.dtype),
            grad_value.to(dtype=value_c.dtype),
            grad_decay,
            grad_bonus,
        )


def triton_wkv5(
    *,
    receptance: Tensor,
    key: Tensor,
    value: Tensor,
    time_decay: Tensor,
    time_first: Tensor,
) -> Tensor:
    """Compute RWKV-5 WKV via fused Triton forward and backward recurrence kernels."""
    _, heads, _, head_width = receptance.shape
    decay = torch.exp(-torch.exp(time_decay.float())).expand(heads, head_width)
    bonus = time_first.float().expand(heads, head_width)
    return _WKV5Autograd.apply(receptance, key, value, decay, bonus)  # type: ignore[return-value]
