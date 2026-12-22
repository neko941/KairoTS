"""Reverse the time axis of each training input."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(kw_only=True)
class Hflip:
    GROUP = "Time axis"

    @dataclass(kw_only=True)
    class Config:
        name: str = "Hflip"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def apply(self, *, batch_x: Tensor, generator: object) -> Tensor:
        return batch_x.flip(dims=(1,))
