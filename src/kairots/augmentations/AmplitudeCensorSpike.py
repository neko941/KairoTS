"""Bend the amplitude of a series, censor it at a random level, and add periodic spikes.

Title: TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning
Authors: Auer et al.
Venue: Conference on Neural Information Processing Systems, 2025
DOI: none
Preprint: arXiv:2505.23719v2
Code: none
ID: 635
Family: Augmentation
Tasks: Forecasting

Each series, history and horizon together, takes every transform with its own probability, in the paper's order; 0 turns one off.

- Amplitude modulation (Algorithm 1) multiplies by a line through 0 to 5 change points with levels from N(1, 1).
- Censoring (Algorithm 2) clips from below or from above, with even odds, at a uniformly drawn quantile of the series.
- Spike injection (Algorithm 3) adds spikes one period apart, whose shape and height depend on their label in a repeating pattern.

The paper leaves three details open.
Spike heights are added as they are, so they fit series in standard units.
A linear or tophat spike of width w spans w steps in all.
A series shorter than 10 steps draws its period from its own length.
"""

from dataclasses import dataclass
from typing import Annotated

import numpy as np
import torch
from torch import Tensor

from kairots.limits import Range, check

# Paper Table "Spike pattern": the two patterns of a category share its probability.
_PATTERNS = (
    (0.75, ((0,), (0, 1))),
    (0.10, ((0, 1, 2), (0, 0, 1))),
    (0.10, ((0, 0, 1, 1), (0, 1, 0, 2))),
    (0.05, ((0, 0, 0, 0, 0, 1, 1), (0, 0, 0, 0, 0, 1, 2))),
)


@dataclass(kw_only=True)
class AmplitudeCensorSpike:
    GROUP = "Values"
    TASKS = ("Forecasting", "ProbabilisticForecasting")

    @dataclass(kw_only=True)
    class Config:
        name: str = "AmplitudeCensorSpike"
        amplitude_probability: Annotated[float, Range(low=0.0, high=1.0)] = 0.5
        censor_probability: Annotated[float, Range(low=0.0, high=1.0)] = 0.5
        spike_probability: Annotated[float, Range(low=0.0, high=1.0)] = 0.05

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def apply_batch(
        self, *, batch_x: Tensor, batch_y: Tensor, generator: torch.Generator
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if batch_x.shape[2] != batch_y.shape[2]:
            raise ValueError("AmplitudeCensorSpike needs a target for every channel")
        steps = batch_x.shape[1]
        series = torch.cat([batch_x, batch_y], dim=1)
        rows = series.transpose(1, 2).flatten(0, 1).clone()
        chances = torch.rand(len(rows), 3, generator=generator)
        for row, (amplitude, censored, spiked) in zip(rows, chances, strict=True):
            if amplitude < self.config.amplitude_probability:
                row.mul_(_amplitude(length=len(row), generator=generator).to(row))
            if censored < self.config.censor_probability:
                row.copy_(_censor(row=row, generator=generator))
            if spiked < self.config.spike_probability:
                row.add_(_spikes(length=len(row), generator=generator).to(row))
        series = rows.unflatten(0, (len(batch_x), -1)).transpose(1, 2)
        target = series[:, steps:]
        return series[:, :steps], target, target, series.new_ones(())


def _uniform(*, low: float, high: float, generator: torch.Generator) -> float:
    return low + (high - low) * float(torch.rand((), generator=generator))


def _integer(*, low: int, high: int, generator: torch.Generator) -> int:
    """A uniform integer from `low` to `high`, both included."""
    return int(torch.randint(low, high + 1, (), generator=generator))


def _amplitude(*, length: int, generator: torch.Generator) -> Tensor:
    count = min(_integer(low=0, high=5, generator=generator), length - 1)
    inner = torch.randperm(length - 1, generator=generator)[:count] + 1
    points = [0, *sorted(inner.tolist()), length]
    levels = 1 + torch.randn(count + 2, generator=generator)
    return torch.from_numpy(np.interp(np.arange(length), points, levels.numpy()))


def _censor(*, row: Tensor, generator: torch.Generator) -> Tensor:
    level = _uniform(low=0.0, high=1.0, generator=generator)
    threshold = torch.nanquantile(row, level)
    if _integer(low=0, high=1, generator=generator):
        return torch.maximum(row, threshold)
    return torch.minimum(row, threshold)


def _spikes(*, length: int, generator: torch.Generator) -> Tensor:
    longest = min(512, length)
    period = _integer(low=min(10, longest), high=longest, generator=generator)
    weights = torch.tensor([weight for weight, _ in _PATTERNS])
    category = int(torch.multinomial(weights, 1, generator=generator))
    pattern = _PATTERNS[category][1][_integer(low=0, high=1, generator=generator)]
    shift = _integer(low=0, high=len(pattern) - 1, generator=generator)
    last = _integer(low=length - period, high=length - 1, generator=generator)
    kernel = _integer(low=0, high=2, generator=generator)
    centers = torch.arange(last, -1, -period)
    labels = torch.tensor(pattern)[(torch.arange(len(centers)) + shift) % len(pattern)]
    steps = torch.arange(length)
    total = torch.zeros(length)
    for label in sorted(set(pattern)):
        width = period * _uniform(low=0.05, high=0.2, generator=generator)
        height = _uniform(low=0.5, high=3.0, generator=generator)
        distance = (steps.unsqueeze(1) - centers[labels == label]).abs() / width
        if kernel == 0:
            shape = (distance <= 0.5).float()
        elif kernel == 1:
            shape = torch.exp(-0.5 * distance.square())
        else:
            shape = (1 - 2 * distance).clamp_min(0.0)
        total += height * shape.sum(1)
    return total
