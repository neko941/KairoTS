"""Multi-head layer normalization shared by the xLSTM mLSTM and sLSTM layers.

The official xLSTM code applies `F.group_norm` with one group per head over `(batch, heads, steps, head_width)` (`components/ln.py` at NX-AI/xlstm@b6ef486e).
The learnable weight starts at zero and is added to one (`residual_weight`).
"""

import torch
from torch import Tensor, nn
from torch.nn import functional


class MultiHeadLayerNorm(nn.Module):
    """Group-normalize each head independently over its own `head_width` features."""

    def __init__(
        self,
        *,
        width: int,
        heads: int,
        learnable: bool = True,
        bias: bool = False,
        residual_weight: bool = True,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()
        if width < 1 or heads < 1 or width % heads != 0:
            raise ValueError("width must be a positive multiple of heads")
        self.width = width
        self.heads = heads
        self.residual_weight = residual_weight
        self.epsilon = epsilon
        self.weight: nn.Parameter | None = (
            nn.Parameter(torch.zeros(width)) if learnable else None
        )
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(width)) if bias else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.weight is not None:
            if self.residual_weight:
                nn.init.zeros_(self.weight)
            else:
                nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, *, features: Tensor) -> Tensor:
        batch_size, heads, steps, head_width = features.shape
        if heads != self.heads or heads * head_width != self.width:
            raise ValueError(
                f"expected {self.heads} heads of width {self.width // self.heads}, "
                f"got {heads} heads of width {head_width}"
            )
        grouped = features.transpose(1, 2).reshape(batch_size * steps, self.width)
        weight = self.weight
        if weight is not None and self.residual_weight:
            weight = 1.0 + weight
        normalized = functional.group_norm(
            grouped,
            num_groups=self.heads,
            weight=weight,
            bias=self.bias,
            eps=self.epsilon,
        )
        return (
            normalized.reshape(batch_size, steps, self.heads, head_width)
            .transpose(1, 2)
            .contiguous()
        )
