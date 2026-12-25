"""Cross-entropy over class scores (logits).

`class_weights` (empty: all 1) weights each sample's term by its class, as torch `CrossEntropyLoss(weight=...)`.
The mean then divides by the summed weights, not the sample count."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn.functional import cross_entropy

from kairots.metrics._mean import add, mean, merge


class CrossEntropy:
    GROUP = "Classification > Likelihood"
    ROLES = ("loss", "metric")
    TASKS = ("Classification",)
    NEEDS = ("scores", "labels")
    DIRECTION = "min"

    @dataclass(kw_only=True)
    class Config:
        name: str = "CrossEntropy"
        class_weights: tuple[float, ...] = ()

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.total: Tensor | None = None
        self.count: Tensor | int | None = None

    def _weight(self, *, prediction: Tensor) -> Tensor | None:
        if not self.config.class_weights:
            return None
        if len(self.config.class_weights) != prediction.shape[-1]:
            raise ValueError("CrossEntropy needs one class weight per class score")
        return prediction.new_tensor(self.config.class_weights)

    def __call__(self, *, prediction: Tensor, target: Tensor) -> Tensor:
        return cross_entropy(
            prediction, target, weight=self._weight(prediction=prediction)
        )

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        prediction = prediction.double()
        weight = self._weight(prediction=prediction)
        add(
            metric=self,
            total=cross_entropy(prediction, target, weight=weight, reduction="sum"),
            count=target.numel() if weight is None else weight[target].sum(),
        )

    def merge(self, *, other: "CrossEntropy") -> None:
        merge(metric=self, other=other)

    def compute(self) -> float:
        return mean(metric=self)
