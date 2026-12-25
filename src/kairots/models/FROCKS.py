"""Logistic regression on random convolution features that are named by their seeds.

Title: Federated Time Series Classification with ROCKET features
Authors: Casella et al.
Venue: European Symposium on Artificial Neural Networks, 2024
DOI: 10.14428/esann/2024.es2024-61
Preprint: none
Code: https://github.com/MatthiasJakobs/FROCKS/tree/9e0547e33c110adda48097df0a9b94d929ed7cb9
ID: 803302
Family: Model > Convolutional > Random kernels
Tasks: Classification

Each kernel comes from one integer seed, as ROCKET (arXiv:1910.13051v1, Section 3.1) draws it.
Its length is 7, 9 or 11, its weights are normal and centered, and its bias is uniform in [-1, 1].
Its dilation is log-uniform, and half of the kernels pad.
The feature of a kernel is the share of positive values in its output, without ROCKET's maximum.
Every series is standardized on its own first.
The same seed gives another kernel than in the authors' code, which draws through sktime.

`kernels: "shared"` is the paper's naive form.
Every client then uses the `num_kernels` seeds from `first_seed` on, and any strategy trains the weights.
`kernels: "selected"` makes the seeds part of the exchanged state, for the `FROCKS` strategy.

With the `Estimator` learner every call fits the weights from scratch.
It minimizes scikit-learn's default objective, `|w|² / 2 + sum(log loss)`, with a free intercept.
With the `Gradient` learner they are trained as they are, from zero.
The method is for one channel and two classes.
"""

import math
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn
from torch.nn.functional import conv1d, softplus

from kairots.limits import Range, check
from kairots.models.base import Model

LENGTHS = (7, 9, 11)


class FROCKS(Model):
    GROUP = "Convolutional > Random kernels"
    TASKS = ("Classification",)
    REQUIRES = {"learner.name": ("Estimator", "Gradient")}
    seeds: Tensor

    @staticmethod
    def validate(*, experiment: Any) -> None:
        selected = experiment.model.kernels == "selected"
        if selected != (experiment.strategy.name == "FROCKS"):
            raise ValueError(
                "model.kernels 'selected' and the FROCKS strategy need each other"
            )

    @dataclass(kw_only=True)
    class Config:
        name: str = "FROCKS"
        head: str = "Classification"
        # The dilation rule needs a series as long as the longest kernel.
        input_length: Annotated[int, Range(low=11)] = 96
        input_channels: Annotated[int, Range(low=1, high=1)] = 1
        num_classes: Annotated[int, Range(low=2, high=2)] = 2
        num_kernels: Annotated[int, Range(low=1)] = 1000
        kernels: Literal["shared", "selected"] = "shared"
        first_seed: Annotated[int, Range(low=0)] = 0

        def __post_init__(self) -> None:
            check(self)

    config: Config

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        # -1 marks an empty place; its weight stays zero.
        self.register_buffer(
            "seeds",
            config.first_seed + torch.arange(config.num_kernels),
            persistent=config.kernels == "selected",
        )
        self.weight = nn.Parameter(torch.zeros(config.num_kernels))
        self.bias = nn.Parameter(torch.zeros(1))
        self._drawn: tuple[list[int], list[Any]] = ([], [])

    def features(self, *, batch_x: Tensor) -> Tensor:
        """Share of positive outputs [batch, kernels] of series [batch, steps, 1]; empty places give 0."""
        series = batch_x.transpose(1, 2)
        spread = series.std(dim=2, correction=0, keepdim=True)
        series = (series - series.mean(dim=2, keepdim=True)) / (spread + 1e-8)
        seeds = self.seeds.tolist()
        if self._drawn[0] != seeds:
            self._drawn = (seeds, draw(seeds=seeds, steps=self.config.input_length))
        result = series.new_zeros(len(series), len(seeds))
        for places, weights, biases, dilation, padding in self._drawn[1]:
            output = conv1d(
                series,
                weights.to(series),
                biases.to(series),
                dilation=dilation,
                padding=padding,
            )
            result[:, places] = (output > 0).to(series.dtype).mean(dim=2)
        return result

    def classification(self, *, batch_x: Tensor, **_: Any) -> Tensor:
        score = self.features(batch_x=batch_x) @ self.weight + self.bias
        return torch.stack((torch.zeros_like(score), score), dim=1)

    def fit(self, *, batch_x: Tensor, batch_y: Tensor) -> float:
        """Fit weights and intercept to all windows; return the mean log loss."""
        if len(batch_y.unique()) < 2:
            raise ValueError("FROCKS needs training series of both classes")
        with torch.no_grad():
            features = self.features(batch_x=batch_x.to(self.weight.device))
        weight, bias, loss = logistic_regression(
            features=features.double(), labels=batch_y.to(features).double()
        )
        with torch.no_grad():
            self.weight.copy_(weight)
            self.bias.copy_(bias)
        return loss


def draw(
    *, seeds: list[int], steps: int
) -> list[tuple[Tensor, Tensor, Tensor, int, int]]:
    """Kernels of all seeds >= 0, grouped by shape: (places, weights, biases, dilation, padding)."""
    groups: dict[tuple[int, int, int], list[tuple[int, Tensor, Tensor]]] = {}
    for place, seed in enumerate(seeds):
        if seed < 0:
            continue
        generator = torch.Generator().manual_seed(seed)
        length = LENGTHS[int(torch.randint(len(LENGTHS), (), generator=generator))]
        weights = torch.randn(length, generator=generator)
        bias = 2 * torch.rand((), generator=generator) - 1
        exponent = torch.rand((), generator=generator).item()
        dilation = int(2 ** (exponent * math.log2((steps - 1) / (length - 1))))
        padded = bool(torch.randint(2, (), generator=generator))
        padding = (length - 1) * dilation // 2 if padded else 0
        groups.setdefault((length, dilation, padding), []).append(
            (place, weights - weights.mean(), bias)
        )
    return [
        (
            torch.tensor([place for place, _, _ in members]),
            torch.stack([weights for _, weights, _ in members])[:, None],
            torch.stack([bias for _, _, bias in members]),
            dilation,
            padding,
        )
        for (_, dilation, padding), members in groups.items()
    ]


def logistic_regression(
    *, features: Tensor, labels: Tensor
) -> tuple[Tensor, Tensor, float]:
    """Minimize `|w|² / 2 + sum(log loss)` over the weights and a free intercept with L-BFGS."""
    weight = features.new_zeros(features.shape[1], requires_grad=True)
    bias = features.new_zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        max_iter=1000,
        tolerance_grad=1e-9,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def log_loss() -> Tensor:
        score = features @ weight + bias
        return (softplus(score) - labels * score).sum()

    def closure() -> Tensor:
        optimizer.zero_grad()
        objective = weight.square().sum() / 2 + log_loss()
        objective.backward()
        return objective

    with torch.enable_grad():
        optimizer.step(closure)  # pyright: ignore[reportArgumentType]
        loss = log_loss().item() / len(labels)
    return weight.detach(), bias.detach(), loss
