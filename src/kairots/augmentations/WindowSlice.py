"""Crop a shorter contiguous window and resize it to the input length."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._common import resize_sequence


@dataclass(kw_only=True)
class WindowSlice:
    GROUP = "Time axis"

    @dataclass(kw_only=True)
    class Config:
        name: str = "WindowSlice"
        reduce_ratio: float = 0.9

    def __init__(self, *, config: Config) -> None:
        if not 0 < config.reduce_ratio <= 1:
            raise ValueError("WindowSlice reduce_ratio must be in (0, 1]")
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        length = batch_x.shape[1]
        reduced = max(2, math.ceil(self.config.reduce_ratio * length))
        if reduced >= length:
            return batch_x
        samples = []
        for sample in batch_x:
            start = int(torch.randint(length - reduced + 1, (), generator=generator))
            samples.append(
                resize_sequence(
                    batch_x=sample[None, start : start + reduced], length=length
                )[0]
            )
        return torch.stack(samples)
