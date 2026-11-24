"""Cross-entropy over class scores (logits)."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn.functional import cross_entropy

from kairots.metrics._mean import add, mean, merge


class CrossEntropy:
    ROLES = ("loss", "metric")
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config:
        name: str = "CrossEntropy"

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.total: Tensor | None = None
        self.count: Tensor | int | None = None

    def __call__(self, *, prediction: Tensor, target: Tensor) -> Tensor:
        return cross_entropy(prediction, target)

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        add(
            metric=self,
            total=cross_entropy(prediction.double(), target, reduction="sum"),
            count=target.numel(),
        )

    def merge(self, *, other: "CrossEntropy") -> None:
        merge(metric=self, other=other)

    def compute(self) -> float:
        return mean(metric=self)
