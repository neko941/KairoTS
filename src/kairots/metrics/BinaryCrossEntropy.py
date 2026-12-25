"""Binary cross-entropy on two class scores, with a positive-class weight (torch `BCEWithLogitsLoss` `pos_weight`).

The logit is `scores[:, 1] - scores[:, 0]`, so a model returning `[0, logit]` is scored on its own logit.
Class 1 is the positive class; `positive_weight` multiplies its terms."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits

from kairots.metrics._mean import add, mean, merge


class BinaryCrossEntropy:
    GROUP = "Classification > Likelihood"
    ROLES = ("loss", "metric")
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config:
        name: str = "BinaryCrossEntropy"
        positive_weight: float = 1.0

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.total: Tensor | None = None
        self.count: Tensor | int | None = None

    def _losses(self, *, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape[-1] != 2:
            raise ValueError("BinaryCrossEntropy needs two class scores")
        logit = prediction[:, 1] - prediction[:, 0]
        return binary_cross_entropy_with_logits(
            logit,
            target.to(logit.dtype),
            pos_weight=logit.new_tensor(self.config.positive_weight),
            reduction="none",
        )

    def __call__(self, *, prediction: Tensor, target: Tensor) -> Tensor:
        return self._losses(prediction=prediction, target=target).mean()

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        losses = self._losses(prediction=prediction.double(), target=target)
        add(metric=self, total=losses.sum(), count=target.numel())

    def merge(self, *, other: "BinaryCrossEntropy") -> None:
        merge(metric=self, other=other)

    def compute(self) -> float:
        return mean(metric=self)
