"""Reproduce the input window, to pre-train an autoencoder.

The split gives forecasting windows; only the input window is used.
Training and scoring compare the model output with that same window."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class Reconstruction:
    GROUP = "Imputation"
    HEAD = "Forecasting"
    RECONSTRUCTS = False
    LOSS = "MSE"
    METRICS = ("MAE",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "Reconstruction"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def prepare(
        self,
        *,
        batch_x: Tensor,
        batch_y: Tensor,
        output_length: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        return batch_x, batch_x
