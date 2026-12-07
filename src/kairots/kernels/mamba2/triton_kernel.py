"""Triton GPU kernels and autograd wrapper for Mamba2 scalar-decay selective scan."""
# pyright: reportMissingImports=false, reportIndexIssue=false

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _mamba2_forward_kernel(
    values_pointer,
    dt_pointer,
    decay_pointer,
    b_pointer,
    c_pointer,
    output_pointer,
    batch_size,
    length,
    heads,
    state_size,
    head_dimension,
    block_state: tl.constexpr,
    block_head: tl.constexpr,
):
    bh_index = tl.program_id(0)
    state_tile = tl.program_id(1)
    head_tile = tl.program_id(2)
    batch_index = bh_index // heads
    head_index = bh_index % heads

    state_offsets = state_tile * block_state + tl.arange(0, block_state)
    head_offsets = head_tile * block_head + tl.arange(0, block_head)
    state_mask = state_offsets < state_size
    head_mask = head_offsets < head_dimension

    state = tl.zeros((block_state, block_head), dtype=tl.float32)

    for step in range(0, length):
        scalar_offset = (batch_index * length + step) * heads + head_index
        value_base = scalar_offset * head_dimension + head_offsets
        bc_base = (batch_index * length + step) * state_size + state_offsets

        step_dt = tl.load(dt_pointer + scalar_offset).to(tl.float32)
        step_decay = tl.load(decay_pointer + scalar_offset).to(tl.float32)
        step_values = tl.load(
            values_pointer + value_base, mask=head_mask, other=0.0
        ).to(tl.float32)
        step_b = tl.load(b_pointer + bc_base, mask=state_mask, other=0.0).to(tl.float32)
        step_c = tl.load(c_pointer + bc_base, mask=state_mask, other=0.0).to(tl.float32)

        alpha = tl.exp(step_decay)
        state = alpha * state + (step_dt * step_b)[:, None] * step_values[None, :]
        partial_output = tl.sum(step_c[:, None] * state, axis=0)
        output_offset = (
            ((state_tile * batch_size + batch_index) * length + step) * heads
            + head_index
        ) * head_dimension + head_offsets
        tl.store(output_pointer + output_offset, partial_output, mask=head_mask)


@triton.jit
def _mamba2_backward_c_kernel(
    values_pointer,
    dt_pointer,
    decay_pointer,
    b_pointer,
    grad_output_pointer,
    grad_c_pointer,
    batch_size,
    length,
    heads,
    state_size,
    head_dimension,
    block_state: tl.constexpr,
    block_head: tl.constexpr,
):
    bh_index = tl.program_id(0)
    state_tile = tl.program_id(1)
    head_tile = tl.program_id(2)
    batch_index = bh_index // heads
    head_index = bh_index % heads

    state_offsets = state_tile * block_state + tl.arange(0, block_state)
    head_offsets = head_tile * block_head + tl.arange(0, block_head)
    state_mask = state_offsets < state_size
    head_mask = head_offsets < head_dimension

    state = tl.zeros((block_state, block_head), dtype=tl.float32)

    for step in range(0, length):
        scalar_offset = (batch_index * length + step) * heads + head_index
        value_base = scalar_offset * head_dimension + head_offsets
        bc_base = (batch_index * length + step) * state_size + state_offsets

        step_dt = tl.load(dt_pointer + scalar_offset).to(tl.float32)
        step_decay = tl.load(decay_pointer + scalar_offset).to(tl.float32)
        step_values = tl.load(
            values_pointer + value_base, mask=head_mask, other=0.0
        ).to(tl.float32)
        step_b = tl.load(b_pointer + bc_base, mask=state_mask, other=0.0).to(tl.float32)
        step_grad_output = tl.load(
            grad_output_pointer + value_base, mask=head_mask, other=0.0
        ).to(tl.float32)

        alpha = tl.exp(step_decay)
        state = alpha * state + (step_dt * step_b)[:, None] * step_values[None, :]
        grad_c_partial = tl.sum(state * step_grad_output[None, :], axis=1)
        grad_c_offset = (
            ((head_tile * batch_size + batch_index) * heads + head_index) * length
            + step
        ) * state_size + state_offsets
        tl.store(grad_c_pointer + grad_c_offset, grad_c_partial, mask=state_mask)


@triton.jit
def _mamba2_backward_vbd_kernel(
    values_pointer,
    dt_pointer,
    decay_pointer,
    b_pointer,
    c_pointer,
    grad_output_pointer,
    grad_values_pointer,
    grad_b_pointer,
    grad_dt_pointer,
    batch_size,
    length,
    heads,
    state_size,
    head_dimension,
    head_tiles,
    block_state: tl.constexpr,
    block_head: tl.constexpr,
):
    bh_index = tl.program_id(0)
    state_tile = tl.program_id(1)
    head_tile = tl.program_id(2)
    batch_index = bh_index // heads
    head_index = bh_index % heads

    state_offsets = state_tile * block_state + tl.arange(0, block_state)
    head_offsets = head_tile * block_head + tl.arange(0, block_head)
    state_mask = state_offsets < state_size
    head_mask = head_offsets < head_dimension

    grad_state = tl.zeros((block_state, block_head), dtype=tl.float32)

    for reverse_offset in range(0, length):
        step = length - 1 - reverse_offset
        scalar_offset = (batch_index * length + step) * heads + head_index
        value_base = scalar_offset * head_dimension + head_offsets
        bc_base = (batch_index * length + step) * state_size + state_offsets

        step_dt = tl.load(dt_pointer + scalar_offset).to(tl.float32)
        step_decay = tl.load(decay_pointer + scalar_offset).to(tl.float32)
        step_values = tl.load(
            values_pointer + value_base, mask=head_mask, other=0.0
        ).to(tl.float32)
        step_b = tl.load(b_pointer + bc_base, mask=state_mask, other=0.0).to(tl.float32)
        step_c = tl.load(c_pointer + bc_base, mask=state_mask, other=0.0).to(tl.float32)
        step_grad_output = tl.load(
            grad_output_pointer + value_base, mask=head_mask, other=0.0
        ).to(tl.float32)

        grad_state = grad_state + step_c[:, None] * step_grad_output[None, :]
        b_dot_state = tl.sum(step_b[:, None] * grad_state, axis=0)

        grad_v_partial = step_dt * b_dot_state
        grad_b_partial = step_dt * tl.sum(step_values[None, :] * grad_state, axis=1)
        grad_dt_partial = tl.sum(step_values * b_dot_state, axis=0)

        grad_v_offset = (
            ((state_tile * batch_size + batch_index) * length + step) * heads
            + head_index
        ) * head_dimension + head_offsets
        grad_b_offset = (
            ((head_tile * batch_size + batch_index) * heads + head_index) * length
            + step
        ) * state_size + state_offsets
        grad_dt_offset = (
            ((state_tile * head_tiles + head_tile) * batch_size + batch_index)
            * length
            * heads
            + step * heads
            + head_index
        )

        tl.store(grad_values_pointer + grad_v_offset, grad_v_partial, mask=head_mask)
        tl.store(grad_b_pointer + grad_b_offset, grad_b_partial, mask=state_mask)
        tl.store(grad_dt_pointer + grad_dt_offset, grad_dt_partial)

        grad_state = tl.exp(step_decay) * grad_state


def _tile_sizes(*, state_size: int, head_dimension: int) -> tuple[int, int, int, int]:
    block_state = min(64, max(16, int(triton.next_power_of_2(state_size))))
    block_head = min(64, max(16, int(triton.next_power_of_2(head_dimension))))
    state_tiles = (state_size + block_state - 1) // block_state
    head_tiles = (head_dimension + block_head - 1) // block_head
    return block_state, block_head, state_tiles, head_tiles


class _SelectiveScanAutograd(torch.autograd.Function):
    @staticmethod
    def forward(  # positional: torch.autograd.Function
        context: Any,
        values: Tensor,
        dt: Tensor,
        decay: Tensor,
        b: Tensor,
        c: Tensor,
    ) -> Tensor:
        batch_size, length, heads, head_dimension = values.shape
        state_size = b.shape[-1]
        values_c = values.contiguous()
        dt_c = dt.contiguous()
        decay_c = decay.contiguous()
        b_c = b.contiguous()
        c_c = c.contiguous()

        block_state, block_head, state_tiles, head_tiles = _tile_sizes(
            state_size=state_size, head_dimension=head_dimension
        )
        partial_output = torch.empty(
            (state_tiles, batch_size, length, heads, head_dimension),
            device=values.device,
            dtype=torch.float32,
        )
        _mamba2_forward_kernel[(batch_size * heads, state_tiles, head_tiles)](
            values_c,
            dt_c,
            decay_c,
            b_c,
            c_c,
            partial_output,
            batch_size,
            length,
            heads,
            state_size,
            head_dimension,
            block_state=tl.constexpr(block_state),
            block_head=tl.constexpr(block_head),
        )
        output = (
            partial_output.squeeze(0) if state_tiles == 1 else partial_output.sum(dim=0)
        )
        typed_output = output.to(dtype=values.dtype)
        context.save_for_backward(values_c, dt_c, decay_c, b_c, c_c, output)
        return typed_output

    @staticmethod
    def backward(  # type: ignore[override] # positional: torch.autograd.Function
        context: Any, grad_output: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        values_c, dt_c, decay_c, b_c, c_c, output_fp32 = context.saved_tensors
        batch_size, length, heads, head_dimension = values_c.shape
        state_size = b_c.shape[-1]
        grad_output_c = grad_output.contiguous()
        block_state, block_head, state_tiles, head_tiles = _tile_sizes(
            state_size=state_size, head_dimension=head_dimension
        )
        grid = (batch_size * heads, state_tiles, head_tiles)

        grad_c_partial = torch.empty(
            (head_tiles, batch_size, heads, length, state_size),
            device=values_c.device,
            dtype=torch.float32,
        )
        _mamba2_backward_c_kernel[grid](
            values_c,
            dt_c,
            decay_c,
            b_c,
            grad_output_c,
            grad_c_partial,
            batch_size,
            length,
            heads,
            state_size,
            head_dimension,
            block_state=tl.constexpr(block_state),
            block_head=tl.constexpr(block_head),
        )

        grad_values_partial = torch.empty(
            (state_tiles, batch_size, length, heads, head_dimension),
            device=values_c.device,
            dtype=torch.float32,
        )
        grad_b_partial = torch.empty(
            (head_tiles, batch_size, heads, length, state_size),
            device=values_c.device,
            dtype=torch.float32,
        )
        grad_dt_partial = torch.empty(
            (state_tiles * head_tiles, batch_size, length, heads),
            device=values_c.device,
            dtype=torch.float32,
        )
        _mamba2_backward_vbd_kernel[grid](
            values_c,
            dt_c,
            decay_c,
            b_c,
            c_c,
            grad_output_c,
            grad_values_partial,
            grad_b_partial,
            grad_dt_partial,
            batch_size,
            length,
            heads,
            state_size,
            head_dimension,
            head_tiles,
            block_state=tl.constexpr(block_state),
            block_head=tl.constexpr(block_head),
        )

        grad_c = grad_c_partial.sum(dim=(0, 2))
        grad_values = (
            grad_values_partial.squeeze(0)
            if state_tiles == 1
            else grad_values_partial.sum(dim=0)
        )
        grad_b = grad_b_partial.sum(dim=(0, 2))
        grad_dt = (
            grad_dt_partial.squeeze(0)
            if state_tiles * head_tiles == 1
            else grad_dt_partial.sum(dim=0)
        )

        delta = (grad_output_c.double() * output_fp32.double()).sum(
            dim=-1
        ) - dt_c.double() * grad_dt.double()
        grad_decay = delta.flip(1).cumsum(dim=1).flip(1)
        grad_decay[:, 0, :] = 0.0

        return (
            grad_values.to(dtype=values_c.dtype),
            grad_dt.to(dtype=dt_c.dtype),
            grad_decay.to(dtype=decay_c.dtype),
            grad_b.to(dtype=b_c.dtype),
            grad_c.to(dtype=c_c.dtype),
        )


def triton_selective_scan(
    *, values: Tensor, dt: Tensor, decay: Tensor, b: Tensor, c: Tensor
) -> Tensor:
    """Compute Mamba2 scalar-decay selective scan via fused Triton kernels."""
    return _SelectiveScanAutograd.apply(values, dt, decay, b, c)  # type: ignore[return-value]
