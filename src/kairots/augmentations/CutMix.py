"""Replace one contiguous time interval and weight both target losses."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._mixup import paired_indices


@dataclass(kw_only=True)
class CutMix:
    GROUP = "Mixing"
    TASKS = ("Forecasting", "Classification")
    REQUIRES = {"learner.name": ("Gradient",)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "CutMix"
        ratio: float = 0.5

    def __init__(self, *, config: Config) -> None:
        if not 0 < config.ratio <= 1:
            raise ValueError("CutMix ratio must be in (0, 1]")
        self.config = config

    def apply_batch(
        self, *, batch_x: Tensor, batch_y: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if batch_x.ndim != 3 or batch_x.shape[0] != batch_y.shape[0]:
            raise ValueError("CutMix expects aligned [batch, time, channel] tensors")
        paired = paired_indices(batch_x=batch_x, generator=generator)
        size = min(
            batch_x.shape[1],
            max(1, math.ceil(self.config.ratio * batch_x.shape[1])),
        )
        start = int(torch.randint(batch_x.shape[1] - size + 1, (), generator=generator))
        mixed = batch_x.clone()
        mixed[:, start : start + size] = batch_x[paired, start : start + size]
        mixing = batch_x.new_tensor(1 - size / batch_x.shape[1])
        return mixed, batch_y, batch_y[paired], mixing
