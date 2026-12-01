"""Single-label sequence classification task semantics.

Whole sequences go in and one class index comes out; targets are integer labels."""

from dataclasses import dataclass
from typing import Any


@dataclass(kw_only=True)
class Classification:
    GROUP = "Classification"
    HEAD = "Classification"
    RECONSTRUCTS = False
    LOSS = "CrossEntropy"
    METRICS = ("Accuracy", "MacroF1")

    @dataclass(kw_only=True)
    class Config:
        name: str = "Classification"

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def prepare(
        self,
        *,
        batch_x: Any,
        batch_y: Any,
        output_length: int,
        generator: Any = None,
    ) -> tuple[Any, Any]:
        return batch_x, batch_y
