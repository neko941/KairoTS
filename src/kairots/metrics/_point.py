"""Accumulators shared by the point forecast measures.

A measure states its `terms` per scored position; a base sums them, keeps them for a median, or sums them per series.
Positions whose target or context (scale, benchmark) is not finite are not scored.
Everything is float64, so merging clients stays exact.
Subclasses declare ROLES, TASKS, NEEDS, DIRECTION and PHASES in their own body: the registry reads them from the source."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


class _Mean:
    """Mean of `terms` over every scored position."""

    @dataclass(kw_only=True)
    class Config:
        name: str = ""

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        self.total: Tensor | None = None
        self.count: Tensor | None = None

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        raise NotImplementedError

    def update(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> None:
        values = _align(prediction=prediction, target=target, context=context)
        scored = _scored(values=values)
        self._add(
            total=self.terms(**{name: value[scored] for name, value in values.items()})
        )

    def _add(self, *, total: Tensor) -> None:
        count = torch.tensor(float(total.numel()), dtype=torch.float64)
        self.total = total.sum() if self.total is None else self.total + total.sum()
        self.count = count if self.count is None else self.count + count

    def merge(self, *, other: Any) -> None:
        if other.total is None:
            return
        self.total = other.total if self.total is None else self.total + other.total
        self.count = other.count if self.count is None else self.count + other.count

    def compute(self) -> float:
        if self.total is None or self.count is None or not self.count:
            raise ValueError(f"{type(self).__name__} has no observations")
        return float(self.total.item()) / float(self.count.item())


class _Median:
    """Exact median of `terms`, so every term is kept; an even count averages the middle two."""

    @dataclass(kw_only=True)
    class Config:
        name: str = ""

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        self.values: list[Tensor] = []

    def terms(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> Tensor:
        raise NotImplementedError

    def update(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> None:
        values = _align(prediction=prediction, target=target, context=context)
        scored = _scored(values=values)
        self.values.append(
            self.terms(**{name: value[scored] for name, value in values.items()})
        )

    def merge(self, *, other: Any) -> None:
        self.values += other.values

    def compute(self) -> float:
        if not sum(len(value) for value in self.values):
            raise ValueError(f"{type(self).__name__} has no observations")
        ordered = torch.cat(self.values).sort().values
        middle = ordered[[(len(ordered) - 1) // 2, len(ordered) // 2]]
        return float(middle.mean().item())


class _Series:
    """Sums of `terms` per series: a series is one channel of one client, so a merge adds series."""

    @dataclass(kw_only=True)
    class Config:
        name: str = ""

    def __init__(self, *, config: Config | None = None) -> None:
        self.config = config or self.Config()
        self.sums: Tensor | None = None

    def terms(
        self, *, prediction: Tensor, target: Tensor, **context: Tensor
    ) -> tuple[Tensor, ...]:
        raise NotImplementedError

    def update(self, *, prediction: Tensor, target: Tensor, **context: Tensor) -> None:
        values = _align(prediction=prediction, target=target, context=context)
        scored = _scored(values=values)
        terms = self.terms(
            **{name: value.where(scored, 0.0) for name, value in values.items()}
        )
        # [1 + terms, series]; the first row counts the scored positions.
        sums = torch.stack(
            [value.double().flatten(end_dim=-2).sum(0) for value in (scored, *terms)]
        )
        self.sums = sums if self.sums is None else self.sums + sums

    def merge(self, *, other: Any) -> None:
        if other.sums is None:
            return
        self.sums = (
            other.sums if self.sums is None else torch.cat((self.sums, other.sums), 1)
        )

    def series(self) -> Tensor:
        """`[1 + terms, series]` sums of the series with a scored position."""
        if self.sums is None or not self.sums[0].any():
            raise ValueError(f"{type(self).__name__} has no observations")
        return self.sums[:, self.sums[0] > 0]


def _align(
    *, prediction: Tensor, target: Tensor, context: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Every tensor in float64 and in the target's shape; a (windows, channels) context covers the horizon."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction {tuple(prediction.shape)} and target {tuple(target.shape)} differ in shape"
        )
    return {"prediction": prediction.double(), "target": target.double()} | {
        name: (value[:, None, :] if value.dim() == 2 else value)
        .to(target.device)
        .double()
        .expand_as(target)
        for name, value in context.items()
    }


def _scored(*, values: dict[str, Tensor]) -> Tensor:
    scored = values["target"].isfinite()
    for name, value in values.items():
        if name != "prediction":
            scored = scored & value.isfinite()
    return scored


def weights(*, config: Any, target: Tensor) -> Tensor:
    """`config.weights` shaped to multiply `[windows, horizon, channels]`; ones when empty."""
    if not config.weights:
        return target.new_ones(1, 1, 1)
    axis = 2 if config.weights_over == "channels" else 1
    if len(config.weights) != target.shape[axis]:
        raise ValueError(
            f"{config.name} has {len(config.weights)} weights for {target.shape[axis]} {config.weights_over}"
        )
    return target.new_tensor(config.weights).reshape(
        1, *((-1, 1) if axis == 1 else (1, -1))
    )
