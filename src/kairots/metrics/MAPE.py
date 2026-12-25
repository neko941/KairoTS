"""Mean absolute percentage error over the pooled test set: mean ``|(p - t) / t|``, as a fraction.

Error type: Percentage
Symmetry: Asymmetric; exchanging forecast and target changes it.
Caveat: Needs a meaningful zero; a zero target makes it infinite.
Error source: https://arxiv.org/abs/2203.10716 Eq. 16

The XLinear code's `utils/metrics.py` `MAPE` (Zaiwen/XLinear@8398e656), which XLinear's Table 3 reports.
A zero target makes it infinite, as in that code; non-finite targets are left out.
Test-only: it is for reporting."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(kw_only=True)
class MAPE:
    GROUP = "Point forecast > Percentage"
    ROLES = ("metric",)
    TASKS = ("Forecasting",)
    NEEDS = ("point_prediction", "target")
    DIRECTION = "min"
    PHASES = ("test",)

    total: Tensor | None = None
    count: Tensor | None = None

    @dataclass(kw_only=True)
    class Config:
        name: str = "MAPE"

    def __init__(self, *, config: Config | None = None) -> None:
        self.total = None
        self.count = None

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        target = target.double()
        scored = target.isfinite()
        value = ((prediction.double()[scored] - target[scored]) / target[scored]).abs()
        self._add(total=value.sum(), count=scored.sum().double())

    def merge(self, *, other: MAPE) -> None:
        if other.total is not None and other.count is not None:
            self._add(total=other.total, count=other.count)

    def _add(self, *, total: Tensor, count: Tensor) -> None:
        self.total = total if self.total is None else self.total + total
        self.count = count if self.count is None else self.count + count

    def compute(self) -> float:
        if self.total is None or self.count is None or not self.count:
            raise ValueError("MAPE has no observations")
        return float((self.total / self.count).item())
