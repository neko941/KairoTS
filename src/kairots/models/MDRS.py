"""Mahalanobis distance of reservoir states for anomaly detection.

Title: Federated Learning with Reservoir State Analysis for Time Series Anomaly Detection
Authors: Nogami et al.
Venue: International Joint Conference on Neural Networks, 2025
DOI: 10.1109/ijcnn64981.2025.11228565
Preprint: arXiv:2502.05679v2
Code: https://github.com/Key5n/IncFed-MDRS/tree/c9c85ee208df741afc91cc986a1f7fca541e2610
ID: 18487
Family: Model > Recurrent > Reservoir
Tasks: Anomaly detection

A fixed random reservoir turns the series into states `x(t) = (1 - a) x(t-1) + a tanh(W_in u(t) + W x(t-1))`.
Training on normal data sums `x xᵀ` over the steps and inverts the sum plus `delta I`; nothing is trained by gradient.
The anomaly score of a step is `xᵀ P x`, with `P` the inverse.

- `kept_nodes` keeps a random subset of the states for the sum and the score; the whole reservoir still runs.
- `online` updates `P` step by step with the Woodbury formula instead of one inversion; the result is the same.
- `washout` leaves the first training steps out of the sum; the paper uses every step, the authors' code skips 11.

The reservoir follows from `reservoir_seed`, so every client has the same one and only `P` is a parameter.
It has the distribution of the authors' code, not its exact random draw.
Windows must tile each series in time order: set `learner.chronological` with the Estimator learner.
Steps after the last whole window are not read; `data.split.window_length` 1 reads all of them.
Under Centralized the clients' series follow one another and the state runs on between them.
Under FedAvg the server averages the clients' own `P`, the paper's comparison; `IncFedMDRS` recovers the pooled `P`.
"""

from dataclasses import dataclass
from typing import Annotated, Any

import torch
from torch import Tensor

from kairots.limits import Range, check
from kairots.models.base import Model


class MDRS(Model):
    GROUP = "Recurrent > Reservoir"
    TASKS = ("AnomalyDetection",)
    STRATEGIES = ("LocalOnly", "Centralized", "FedAvg", "IncFedMDRS")
    REQUIRES = {
        "task.name": ("AnomalyDetection",),
        "learner.name": ("Estimator", "Stateless"),
        "data.split.name": ("Predefined",),
        "data.split.train_stride": (0,),
        "data.split.test_stride": (0,),
    }
    input_weight: Tensor
    recurrent_weight: Tensor
    kept: Tensor
    state: Tensor
    precision: Tensor

    @staticmethod
    def validate(*, experiment: Any) -> None:
        if not getattr(experiment.learner, "chronological", True):
            raise ValueError(
                "MDRS reads the series in time order; set learner.chronological"
            )
        if getattr(experiment.data.partition, "deal", "") == "iid":
            raise ValueError(
                "MDRS needs contiguous series; deal='iid' shuffles the steps"
            )

    @dataclass(kw_only=True)
    class Config:
        name: str = "MDRS"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=0)] = 0
        output_length: Annotated[int, Range(low=1)] = 1
        input_channels: Annotated[int, Range(low=1)] = 25
        # Reservoir nodes, and how many of them the covariance keeps.
        reservoir_size: Annotated[int, Range(low=1)] = 500
        kept_nodes: Annotated[int, Range(low=1)] = 200
        leaking_rate: Annotated[float, Range(low=0, low_open=True, high=1)] = 1.0
        spectral_radius: Annotated[float, Range(low=0, low_open=True)] = 0.95
        input_scale: Annotated[float, Range(low=0, low_open=True)] = 0.001
        # Share of node pairs that are connected.
        density: Annotated[float, Range(low=0, low_open=True, high=1)] = 0.05
        # Ridge added to the covariance before its inversion.
        delta: Annotated[float, Range(low=0, low_open=True)] = 1e-4
        washout: Annotated[int, Range(low=0)] = 0
        online: bool = False
        reservoir_seed: int = 0

        def __post_init__(self) -> None:
            check(self)
            if self.kept_nodes > self.reservoir_size:
                raise ValueError("kept_nodes cannot exceed reservoir_size")

    config: Config

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        input_weight, recurrent_weight, kept = reservoir(config=config)
        self.register_buffer("input_weight", input_weight, persistent=False)
        self.register_buffer("recurrent_weight", recurrent_weight, persistent=False)
        self.register_buffer("kept", kept, persistent=False)
        self.register_buffer(
            "state", input_weight.new_zeros(config.reservoir_size), persistent=False
        )
        self.register_buffer(
            "precision",
            torch.eye(config.kept_nodes, dtype=torch.float64) / config.delta,
        )

    def start_series(self) -> None:
        """Forget the previous series: the state restarts at zero."""
        self.state = torch.zeros_like(self.state)

    def states(self, *, series: Tensor) -> Tensor:
        """Kept reservoir states [steps, nodes] of a series [steps, channels], going on from the last one."""
        rate, state = self.config.leaking_rate, self.state
        rows = []
        # Each step needs the previous state, so only the input term is batched.
        for drive in series.to(self.input_weight) @ self.input_weight.T:
            state = (1 - rate) * state + rate * torch.tanh(
                self.recurrent_weight @ state + drive
            )
            rows.append(state[self.kept])
        self.state = state
        return torch.stack(rows)

    def anomaly_scores(self, *, series: Tensor) -> Tensor:
        """`xᵀ P x` of every step; call `start_series` before a new series."""
        states = self.states(series=series)
        return ((states @ self.precision) * states).sum(dim=1)

    @torch.no_grad()
    def fit_batches(self, *, batches: Any) -> float:
        """Fit `P` on batches of consecutive windows; returns the mean training score."""
        config = self.config
        size = config.kept_nodes
        covariance = self.precision.new_zeros(size, size)
        precision = torch.eye(size).to(self.precision) / config.delta
        self.start_series()
        steps = 0
        for batch in batches:
            states = self.states(series=batch[1].flatten(0, 1))
            states = states[max(config.washout - steps, 0) :]
            steps += batch[1].shape[0] * batch[1].shape[1]
            covariance += states.T @ states
            if config.online:
                for state in states:
                    gain = precision @ state
                    precision -= torch.outer(gain, gain) / (1 + state @ gain)
        if steps <= config.washout:
            raise ValueError(f"washout={config.washout} leaves no training step")
        self.precision = (
            precision
            if config.online
            else inverse(covariance=covariance, delta=config.delta)
        )
        return float((self.precision * covariance).sum()) / (steps - config.washout)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        """Scores [batch, steps, 1] of the windows read as one series; MDRS reconstructs nothing."""
        self.start_series()
        scores = self.anomaly_scores(series=batch_x.flatten(0, 1))
        return scores.reshape(*batch_x.shape[:2], 1)


def inverse(*, covariance: Tensor, delta: float) -> Tensor:
    """`(covariance + delta I)⁻¹`, exactly symmetric."""
    ridge = delta * torch.eye(len(covariance)).to(covariance)
    return torch.cholesky_inverse(torch.linalg.cholesky(covariance + ridge))


def reservoir(*, config: Any) -> tuple[Tensor, Tensor, Tensor]:
    """Input weights, recurrent weights and kept nodes drawn from `reservoir_seed`."""
    generator = torch.Generator().manual_seed(config.reservoir_seed)
    size = config.reservoir_size

    def uniform(*, columns: int) -> Tensor:
        draw = torch.rand(size, columns, dtype=torch.float64, generator=generator)
        return 2 * draw - 1

    # An undirected random graph with a fixed number of edges, and a weight per direction.
    first, second = torch.triu_indices(size, size, offset=1)
    edges = torch.randperm(len(first), generator=generator)[
        : int(size * (size - 1) * config.density / 2)
    ]
    graph = torch.zeros(size, size, dtype=torch.float64)
    graph[first[edges], second[edges]] = 1
    recurrent = (graph + graph.T) * uniform(columns=size)
    radius = torch.linalg.eigvals(recurrent).abs().max()
    if radius == 0:
        raise ValueError(
            "the reservoir has no recurrence; raise reservoir_size or density"
        )
    return (
        config.input_scale * uniform(columns=config.input_channels),
        recurrent * (config.spectral_radius / radius),
        torch.randperm(size, generator=generator)[: config.kept_nodes],
    )
