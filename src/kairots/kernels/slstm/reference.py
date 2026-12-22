"""Pure-PyTorch stabilized sLSTM step loop for CPU execution and parity.

The loop follows the xLSTM paper and the official xLSTM vanilla cell at `blocks/slstm/src/vanilla/slstm.py` (NX-AI/xlstm@b6ef486e).
The first-step stabilizer uses `torch.where` instead of a data-dependent Python branch, as in TiRex, so the loop compiles and does not synchronize on GPU data.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional


def slstm_reference(
    *,
    gates: Tensor,
    recurrent_kernel: Tensor,
    bias: Tensor,
    forget_gate_clip: float | None = None,
) -> Tensor:
    """Run the stabilized sLSTM recurrence over a sequence.

    Args:
        gates: gate pre-activations `(batch, steps, 4 * hidden)`, with the gate
            blocks ordered `[input, forget, cell, output]` and each block laid out
            head-major as `hidden = heads * head_width`.
        recurrent_kernel: external recurrent weights
            `(heads, head_width, 4 * head_width)`, where the last axis holds the
            four output-gate blocks of `head_width` each.
        bias: external gate biases `(heads, 4, head_width)`.
        forget_gate_clip: optional upper clamp of the forget pre-activation
            before `logsigmoid` (TiRex uses 15; the xLSTM paper does not clamp).

    Returns:
        Hidden states `(batch, heads, steps, head_width)`.
    """
    batch_size, steps, gate_width = gates.shape
    heads, head_width, kernel_width = recurrent_kernel.shape
    hidden = heads * head_width
    if gate_width != 4 * hidden:
        raise ValueError(f"gates last dimension must be {4 * hidden}, got {gate_width}")
    if kernel_width != 4 * head_width:
        raise ValueError(
            f"recurrent_kernel last dimension must be {4 * head_width}, "
            f"got {kernel_width}"
        )
    if tuple(bias.shape) != (heads, 4, head_width):
        raise ValueError(
            f"bias must have shape {(heads, 4, head_width)}, got {tuple(bias.shape)}"
        )
    if steps == 0:
        return gates.new_zeros(batch_size, heads, 0, head_width)

    kernel = recurrent_kernel.reshape(heads, head_width, 4, head_width).permute(
        0, 2, 3, 1
    )
    bias_internal = bias.unsqueeze(0)
    cell_state = gates.new_zeros(batch_size, heads, head_width)
    normalizer_state = gates.new_zeros(batch_size, heads, head_width)
    max_state = gates.new_zeros(batch_size, heads, head_width)
    hidden_state = gates.new_zeros(batch_size, heads, head_width)
    outputs = []

    for step in range(steps):
        input_preact = (
            gates[:, step].reshape(batch_size, 4, heads, head_width).permute(0, 2, 1, 3)
        )
        recurrent = torch.einsum("bhi,hgoi->bhgo", hidden_state, kernel)
        raw = input_preact + recurrent + bias_internal
        input_raw, forget_raw, cell_raw, output_raw = raw.unbind(dim=2)
        if forget_gate_clip is not None:
            forget_raw = forget_raw.clamp(max=forget_gate_clip)

        log_forget_plus_max = max_state + functional.logsigmoid(forget_raw)
        max_new = torch.where(
            normalizer_state == 0,
            input_raw,
            torch.maximum(input_raw, log_forget_plus_max),
        )
        input_gate = torch.minimum(
            torch.exp(input_raw - max_new), torch.ones_like(input_raw)
        )
        forget_gate = torch.minimum(
            torch.exp(log_forget_plus_max - max_new), torch.ones_like(input_raw)
        )
        output_gate = torch.sigmoid(output_raw)

        cell_state = forget_gate * cell_state + input_gate * torch.tanh(cell_raw)
        normalizer_state = forget_gate * normalizer_state + input_gate
        hidden_state = output_gate * cell_state / normalizer_state
        max_state = max_new
        outputs.append(hidden_state)

    return torch.stack(outputs, dim=2)
