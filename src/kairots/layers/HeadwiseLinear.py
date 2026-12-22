"""Per-head linear projection shared by the xLSTM mLSTM and sLSTM layers.

The official xLSTM code calls this `LinearHeadwiseExpand` (`components/linear_headwise.py` at NX-AI/xlstm@b6ef486e).
Each head projects its own slice of the input independently, with weight shape `(heads, out_width, in_width)`.
"""

import math

import torch
from torch import Tensor, nn


class HeadwiseLinear(nn.Module):
    """Project each head separately from `heads * in_width` to `heads * out_width`."""

    def __init__(
        self, *, heads: int, in_width: int, out_width: int, bias: bool = False
    ) -> None:
        super().__init__()
        if heads < 1 or in_width < 1 or out_width < 1:
            raise ValueError("head count and widths must be positive")
        self.heads = heads
        self.in_width = in_width
        self.out_width = out_width
        self.weight = nn.Parameter(torch.empty(heads, out_width, in_width))
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(heads * out_width)) if bias else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(
            self.weight, mean=0.0, std=math.sqrt(2.0 / (5.0 * self.in_width))
        )
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, *, features: Tensor) -> Tensor:
        batch_size, steps, _ = features.shape
        grouped = features.reshape(batch_size, steps, self.heads, self.in_width)
        projected = torch.einsum("...hi,hoi->...ho", grouped, self.weight)
        if self.bias is not None:
            projected = projected + self.bias.reshape(1, 1, self.heads, self.out_width)
        return projected.reshape(batch_size, steps, self.heads * self.out_width)
