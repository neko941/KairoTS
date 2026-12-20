"""Encode sequence position with sinusoidal features.

Title: Attention Is All You Need
Authors: Vaswani et al.
Venue: Conference on Neural Information Processing Systems, 2017
DOI: none
Preprint: arXiv:1706.03762v7
Code: none
ID: 4
Family: Layer
Tasks: Machine translation, Constituency parsing
"""

import math

import torch
from torch import Tensor, nn


def sinusoid(*, rows: int, width: int) -> Tensor:
    """The [rows, width] table: sin(p / 10000^(i / width)) in even columns i, cos in odd ones (Vaswani et al., Sec. 3.5)."""
    positions = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    scales = (
        torch.arange(0, width, 2, dtype=torch.float32) * -(math.log(10000.0) / width)
    ).exp()
    table = torch.zeros(rows, width)
    table[:, 0::2] = torch.sin(positions * scales)
    table[:, 1::2] = torch.cos(positions * scales)
    return table


class PositionalEmbedding(nn.Module):
    def __init__(self, *, d_model: int, max_length: int = 5000) -> None:
        super().__init__()
        self.pe: Tensor
        self.register_buffer(
            "pe", sinusoid(rows=max_length, width=d_model).unsqueeze(0)
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.pe[:, : features.size(1)]
