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


class PositionalEmbedding(nn.Module):
    def __init__(self, *, d_model: int, max_length: int = 5000) -> None:
        super().__init__()
        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        scales = (
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        ).exp()
        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(positions * scales)
        encoding[:, 1::2] = torch.cos(positions * scales)
        self.pe: Tensor
        self.register_buffer("pe", encoding.unsqueeze(0))

    def forward(self, *, features: Tensor) -> Tensor:
        return self.pe[:, : features.size(1)]
