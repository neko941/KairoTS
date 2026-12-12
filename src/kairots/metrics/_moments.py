"""Mergeable pooled moments of predictions and targets for whole-test-set scores (NSE, KGE).

All scored positions of every channel are pooled, as the XLinear code flattens its predictions before scoring.
Non-finite targets are left out; sums are float64, so merging clients stays exact."""

import torch
from torch import Tensor


class _Moments:
    # Subclasses declare ROLES, TASKS, NEEDS, DIRECTION and PHASES in their own body:
    # the registry reads them from the class source.

    # count, sum p, sum t, sum p^2, sum t^2, sum p*t, sum (p - t)^2.

    def update(self, *, prediction: Tensor, target: Tensor) -> None:
        target = target.double()
        scored = target.isfinite()
        p = prediction.double()[scored]
        t = target[scored]
        sums = torch.stack(
            [
                torch.tensor(float(t.numel()), dtype=torch.float64, device=t.device),
                p.sum(),
                t.sum(),
                (p**2).sum(),
                (t**2).sum(),
                (p * t).sum(),
                ((p - t) ** 2).sum(),
            ]
        )
        self.sums = sums if self.sums is None else self.sums + sums.to(self.sums)

    def merge(self, *, other: _Moments) -> None:
        if other.sums is not None:
            self.sums = other.sums if self.sums is None else self.sums + other.sums

    def moments(self) -> tuple[float, ...]:
        if self.sums is None or not self.sums[0]:
            raise ValueError(f"{type(self).__name__} has no observations")
        return tuple(float(value) for value in self.sums.tolist())
