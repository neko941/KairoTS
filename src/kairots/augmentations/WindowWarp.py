"""Locally stretch or shrink a random window and restore sequence length."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._common import resize_sequence


@dataclass(kw_only=True)
class WindowWarp:
    GROUP = "Time axis"

    @dataclass(kw_only=True)
    class Config:
        name: str = "WindowWarp"
        window_ratio: float = 0.3

    def __init__(self, *, config: Config) -> None:
        if not 0 < config.window_ratio < 1:
            raise ValueError("WindowWarp window_ratio must be in (0, 1)")
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        length = batch_x.shape[1]
        window = math.ceil(self.config.window_ratio * length)
        if length < 4 or length - window < 2:
            return batch_x
        samples = []
        for sample in batch_x:
            start = int(torch.randint(1, length - window, (), generator=generator))
            scale = (0.5, 2.0)[int(torch.randint(2, (), generator=generator))]
            local_length = max(1, math.ceil(window * scale))
            middle = resize_sequence(
                batch_x=sample[None, start : start + window], length=local_length
            )[0]
            warped = torch.cat((sample[:start], middle, sample[start + window :]))
            samples.append(resize_sequence(batch_x=warped[None], length=length)[0])
        return torch.stack(samples)
