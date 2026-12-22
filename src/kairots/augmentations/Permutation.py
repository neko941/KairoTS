"""Permute a random set of equal-or-near-equal time segments."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class Permutation:
    GROUP = "Time axis"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Permutation"
        max_segments: int = 5

    def __init__(self, *, config: Config) -> None:
        if config.max_segments < 1:
            raise ValueError("Permutation max_segments must be positive")
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        if batch_x.shape[1] < 2 or self.config.max_segments < 2:
            return batch_x
        samples = []
        for sample in batch_x:
            count = min(
                int(
                    torch.randint(
                        1, self.config.max_segments + 1, (), generator=generator
                    )
                ),
                sample.shape[0],
            )
            boundaries = (
                torch.randperm(sample.shape[0] - 1, generator=generator)[: count - 1]
                + 1
            )
            pieces = torch.tensor_split(sample, boundaries.sort().values, dim=0)
            order = torch.randperm(len(pieces), generator=generator).tolist()
            samples.append(torch.cat([pieces[index] for index in order], dim=0))
        return torch.stack(samples)
