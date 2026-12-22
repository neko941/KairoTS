"""Reflect each training input around its temporal feature means."""

from dataclasses import dataclass

from torch import Tensor

from kairots.augmentations._mixup import vertical_flip


@dataclass(kw_only=True)
class Vflip:
    GROUP = "Values"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Vflip"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: object) -> Tensor:
        return vertical_flip(batch_x=batch_x)
