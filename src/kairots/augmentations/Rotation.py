"""Apply a random orthogonal rotation across the feature axis."""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.augmentations._common import randn


@dataclass(kw_only=True)
class Rotation:
    GROUP = "Values"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Rotation"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: torch.Generator) -> Tensor:
        matrices = randn(
            shape=(batch_x.shape[0], batch_x.shape[2], batch_x.shape[2]),
            batch_x=batch_x,
            generator=generator,
        )
        rotation, triangular = torch.linalg.qr(matrices)
        signs = torch.diagonal(triangular, dim1=-2, dim2=-1).sign()
        return torch.bmm(batch_x, rotation * signs.unsqueeze(-2))
