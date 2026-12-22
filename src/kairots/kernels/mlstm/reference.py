"""Pure-PyTorch mLSTM operators for CPU execution, parity, and FLOP counting.

The three forms follow the xLSTM paper and the official xLSTM code at `blocks/mlstm/backends.py` (NX-AI/xlstm@b6ef486e).
The forms are parallel (the training form), recurrent step, and chunkwise.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional


def _gate_column(*, gate: Tensor, batch_size: int, heads: int, steps: int) -> Tensor:
    if gate.dim() == 3:
        gate = gate.unsqueeze(-1)
    if tuple(gate.shape) != (batch_size, heads, steps, 1):
        raise ValueError(
            f"gate must have shape {(batch_size, heads, steps, 1)} or "
            f"{(batch_size, heads, steps)}, got {tuple(gate.shape)}"
        )
    return gate


def _gate_sequence(*, gate: Tensor, batch_size: int, heads: int, steps: int) -> Tensor:
    if gate.dim() == 4:
        if tuple(gate.shape) != (batch_size, heads, steps, 1):
            raise ValueError(
                f"gate must have shape {(batch_size, heads, steps, 1)} or "
                f"{(batch_size, heads, steps)}, got {tuple(gate.shape)}"
            )
        return gate.squeeze(-1)
    if tuple(gate.shape) != (batch_size, heads, steps):
        raise ValueError(
            f"gate must have shape {(batch_size, heads, steps, 1)} or "
            f"{(batch_size, heads, steps)}, got {tuple(gate.shape)}"
        )
    return gate


def _gate_scalar(*, gate: Tensor, batch_size: int, heads: int) -> Tensor:
    if gate.dim() == 2:
        gate = gate.reshape(batch_size, heads, 1, 1)
    elif gate.dim() == 3:
        gate = gate.reshape(batch_size, heads, 1, 1)
    if tuple(gate.shape) != (batch_size, heads, 1, 1):
        raise ValueError(
            f"gate must have shape {(batch_size, heads)} or {(batch_size, heads, 1)}, "
            f"got {tuple(gate.shape)}"
        )
    return gate


def parallel_mlstm(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    epsilon: float = 1e-6,
) -> Tensor:
    """Evaluate mLSTM in the stabilized parallel matrix form."""
    batch_size, heads, steps, head_width = queries.shape
    if steps == 0:
        return queries.new_empty(batch_size, heads, 0, head_width)
    input_column = _gate_column(
        gate=input_gate, batch_size=batch_size, heads=heads, steps=steps
    )
    forget_column = _gate_column(
        gate=forget_gate, batch_size=batch_size, heads=heads, steps=steps
    )

    log_forget = functional.logsigmoid(forget_column)
    zeros = queries.new_zeros(batch_size, heads, 1, 1)
    cumulative = torch.cat([zeros, torch.cumsum(log_forget, dim=-2)], dim=-2)
    pairwise = cumulative - cumulative.transpose(-2, -1)
    causal_mask = torch.tril(
        torch.ones(steps, steps, dtype=torch.bool, device=queries.device)
    )
    log_forget_matrix = pairwise[:, :, 1:, 1:].masked_fill(~causal_mask, float("-inf"))

    log_decay = log_forget_matrix + input_column.transpose(-2, -1)
    max_log_decay = log_decay.max(dim=-1, keepdim=True).values
    decay = torch.exp(log_decay - max_log_decay)
    keys_scaled = keys / math.sqrt(head_width)
    combination = (queries @ keys_scaled.transpose(-2, -1)) * decay
    normalizer = torch.maximum(
        combination.sum(dim=-1, keepdim=True).abs(), torch.exp(-max_log_decay)
    )
    return (combination / (normalizer + epsilon)) @ values


def recurrent_mlstm_step(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    state: tuple[Tensor, Tensor, Tensor] | None = None,
    epsilon: float = 1e-6,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
    """Evaluate one stabilized recurrent mLSTM step and return the new state."""
    if queries.dim() != 3 or keys.dim() != 3 or values.dim() != 3:
        raise ValueError(
            "queries, keys and values must have shape (batch, heads, width)"
        )
    batch_size, heads, head_width = queries.shape
    if state is None:
        cell_state = queries.new_zeros(batch_size, heads, head_width, head_width)
        normalizer_state = queries.new_zeros(batch_size, heads, head_width, 1)
        max_state = queries.new_full((batch_size, heads, 1, 1), float("-inf"))
    else:
        cell_state, normalizer_state, max_state = state
    input_preact = _gate_scalar(gate=input_gate, batch_size=batch_size, heads=heads)
    forget_preact = _gate_scalar(gate=forget_gate, batch_size=batch_size, heads=heads)

    log_forget = functional.logsigmoid(forget_preact)
    max_new = torch.maximum(log_forget + max_state, input_preact)
    forget_act = torch.exp(log_forget + max_state - max_new)
    input_act = torch.exp(input_preact - max_new)

    query_column = queries.unsqueeze(-1)
    key_scaled = keys.unsqueeze(-1) / math.sqrt(head_width)
    value_column = values.unsqueeze(-1)
    cell_new = forget_act * cell_state + input_act * (
        key_scaled @ value_column.transpose(-1, -2)
    )
    normalizer_new = forget_act * normalizer_state + input_act * key_scaled

    numerator = query_column.transpose(-1, -2) @ cell_new
    query_dot_normalizer = query_column.transpose(-1, -2) @ normalizer_new
    denominator = (
        torch.maximum(query_dot_normalizer.abs(), torch.exp(-max_new)) + epsilon
    )
    hidden = (numerator / denominator).squeeze(-2)
    return hidden, (cell_new, normalizer_new, max_new)


def recurrent_mlstm(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    epsilon: float = 1e-6,
) -> Tensor:
    """Evaluate mLSTM step by step in the stabilized recurrent form."""
    batch_size, heads, steps, head_width = queries.shape
    if steps == 0:
        return queries.new_empty(batch_size, heads, 0, head_width)
    input_sequence = _gate_sequence(
        gate=input_gate, batch_size=batch_size, heads=heads, steps=steps
    )
    forget_sequence = _gate_sequence(
        gate=forget_gate, batch_size=batch_size, heads=heads, steps=steps
    )
    state: tuple[Tensor, Tensor, Tensor] | None = None
    outputs = []
    for step in range(steps):
        hidden, state = recurrent_mlstm_step(
            queries=queries[:, :, step],
            keys=keys[:, :, step],
            values=values[:, :, step],
            input_gate=input_sequence[:, :, step],
            forget_gate=forget_sequence[:, :, step],
            state=state,
            epsilon=epsilon,
        )
        outputs.append(hidden)
    return torch.stack(outputs, dim=2)


def chunkwise_mlstm(
    *,
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    input_gate: Tensor,
    forget_gate: Tensor,
    chunk_size: int = 64,
    epsilon: float = 1e-6,
) -> Tensor:
    """Evaluate mLSTM in the stabilized chunkwise form, padding a partial last chunk."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    batch_size, heads, steps, head_width = queries.shape
    if steps == 0:
        return queries.new_empty(batch_size, heads, 0, head_width)
    input_sequence = _gate_sequence(
        gate=input_gate, batch_size=batch_size, heads=heads, steps=steps
    )
    forget_sequence = _gate_sequence(
        gate=forget_gate, batch_size=batch_size, heads=heads, steps=steps
    )

    padded_steps = (steps + chunk_size - 1) // chunk_size * chunk_size
    padding = padded_steps - steps
    if padding > 0:
        padded_queries = functional.pad(queries, (0, 0, 0, padding))
        padded_keys = functional.pad(keys, (0, 0, 0, padding))
        padded_values = functional.pad(values, (0, 0, 0, padding))
        padded_input = functional.pad(input_sequence, (0, padding))
        padded_forget = functional.pad(forget_sequence, (0, padding), value=50.0)
    else:
        padded_queries = queries
        padded_keys = keys
        padded_values = values
        padded_input = input_sequence
        padded_forget = forget_sequence

    chunk_count = padded_steps // chunk_size
    chunk_shape = (batch_size, heads, chunk_count, chunk_size, head_width)
    query_chunks = padded_queries.reshape(chunk_shape) / math.sqrt(head_width)
    key_chunks = padded_keys.reshape(chunk_shape)
    value_chunks = padded_values.reshape(chunk_shape)
    log_forget = functional.logsigmoid(padded_forget).reshape(
        batch_size, heads, chunk_count, chunk_size
    )
    cumulative_forget = log_forget.cumsum(dim=3)
    input_chunks = padded_input.reshape(batch_size, heads, chunk_count, chunk_size)
    total_forget = cumulative_forget[..., -1]

    log_gates_with_total = input_chunks - cumulative_forget + total_forget.unsqueeze(-1)
    chunk_max = log_gates_with_total.max(dim=3, keepdim=True).values
    chunk_weights = torch.exp(log_gates_with_total - chunk_max)
    weighted_values = value_chunks * chunk_weights.unsqueeze(-1)
    chunk_cell = key_chunks.transpose(-1, -2) @ weighted_values
    chunk_normalizer = (key_chunks * chunk_weights.unsqueeze(-1)).sum(dim=-2)

    cell_state = queries.new_zeros(batch_size, heads, head_width, head_width)
    normalizer_state = queries.new_zeros(batch_size, heads, head_width, 1)
    max_state = queries.new_full((batch_size, heads, 1, 1), float("-inf"))
    cell_before = []
    normalizer_before = []
    max_before = []
    for chunk_index in range(chunk_count):
        cell_before.append(cell_state)
        normalizer_before.append(normalizer_state)
        max_before.append(max_state)
        total = total_forget[:, :, chunk_index].reshape(batch_size, heads, 1, 1)
        chunk_peak = chunk_max[:, :, chunk_index].reshape(batch_size, heads, 1, 1)
        max_new = torch.maximum(total + max_state, chunk_peak)
        state_decay = torch.exp(total + max_state - max_new)
        chunk_decay = torch.exp(chunk_peak - max_new)
        cell_state = (
            cell_state * state_decay + chunk_cell[:, :, chunk_index] * chunk_decay
        )
        normalizer_state = normalizer_state * state_decay + (
            chunk_normalizer[:, :, chunk_index].unsqueeze(-1) * chunk_decay
        )
        max_state = max_new

    cell_before_tensor = torch.stack(cell_before, dim=2)
    normalizer_before_tensor = torch.stack(normalizer_before, dim=2)
    max_before_tensor = torch.stack(max_before, dim=2)

    cumulative_forget_rows = cumulative_forget.unsqueeze(-1)
    log_forget_matrix = cumulative_forget_rows - cumulative_forget.unsqueeze(-2)
    causal_mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=queries.device),
        diagonal=1,
    )
    log_forget_matrix = log_forget_matrix.masked_fill(causal_mask, float("-inf"))
    log_decay = log_forget_matrix + input_chunks.unsqueeze(-2)
    max_log_decay = log_decay.max(dim=-1, keepdim=True).values
    stabilizer = torch.maximum(
        max_log_decay, max_before_tensor + cumulative_forget.unsqueeze(-1)
    )
    decay_factor = torch.exp(
        max_before_tensor + cumulative_forget.unsqueeze(-1) - stabilizer
    )
    query_factor = query_chunks * decay_factor
    inter_cell = query_factor @ cell_before_tensor
    inter_normalizer = query_factor @ normalizer_before_tensor
    decay = torch.exp(log_decay - stabilizer)
    combination = (query_chunks @ key_chunks.transpose(-2, -1)) * decay
    normalizer = torch.maximum(
        (combination.sum(dim=-1, keepdim=True) + inter_normalizer).abs(),
        torch.exp(-stabilizer),
    )
    output = (combination @ value_chunks + inter_cell) / (normalizer + epsilon)
    return output.reshape(batch_size, heads, padded_steps, head_width)[
        :, :, :steps, :
    ].contiguous()
