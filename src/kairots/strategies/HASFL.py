"""Adaptive allocation of nested client models from their update divergence.

Title: Capacity Confounds and Coverage Guarantees in Adaptive Sub-model Federated Learning
Authors: Moayedikia and Troncoso Lora
Venue: preprint
DOI: none
Preprint: arXiv:2608.07157v3
Code: https://github.com/amoayedikia/hasfl/tree/a5032461d9e72f1e09a0278b71a1ea10560a57f2
ID: 199541
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification

This user-approved time-series classification port uses the KairoTS CNN and its fixed class outputs.
Algorithms 1 and 2 assign nested prefix slices, train at each client's cap during warm-up, and aggregate compact deltas by sample count.
Section 3 estimates divergence on each participant's covered coordinates, smooths and normalizes the estimates, and reallocates widths periodically.
paper vs code: Algorithm 1 restores the highest-capability caps and Sec. 4.1 uses p_min=0.4.
The code omits this restoration in hasfl/server.py:112–117 and sets p_min=0.25 in its image configs.
The epsilon, cap distribution and LR floor follow official code: hasfl/config.py:48, hasfl/config.py:38 and hasfl/config.py:31.
"""

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn

from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.Sliced import Sliced
from kairots.strategies.Traditional import Traditional


class HASFL(Sliced):
    # SGD and CrossEntropy, with its own round-wise learning-rate decay.
    REQUIRES = {
        "learner.name": ("Gradient",),
        "learner.optimizer.name": ("SGD",),
        "scheduler.name": ("Constant",),
        "evaluation.loss": ("CrossEntropy",),
    }
    GROUP = "Federated"
    TASKS = ("Classification",)
    MODELS = ("CNN",)

    @dataclass(kw_only=True)
    class Config(Sliced.Config):
        name: str = "HASFL"
        iterations: int = 200
        join_ratio: float = 0.5
        model_rates: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
        proportions: tuple[float, ...] = (0.25, 0.35, 0.25, 0.15)
        scale: bool = False
        static_norm: bool = False
        mask: bool = False
        warmup: int = 10
        adapt_interval: int = 5
        norm_interval: int = 20
        reference: Literal["code", "paper"] = "code"
        p_min: float | None = None
        gamma: float = 0.25
        beta: float = 0.9
        epsilon: float = 1e-8
        coverage: bool | None = None
        learning_rate_decay: float = 0.995
        minimum_learning_rate: float = 1e-4

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.scale or self.static_norm or self.mask:
                raise ValueError(
                    "HASFL uses no Scaler, static normalization, or label mask"
                )
            if self.warmup < 0 or min(self.adapt_interval, self.norm_interval) <= 0:
                raise ValueError(
                    "HASFL needs a nonnegative warm-up and positive intervals"
                )
            if self.reference not in ("code", "paper"):
                raise ValueError("HASFL reference must be code or paper")
            if not (0 < self.base_rate < 1 and self.gamma > 0 and 0 <= self.beta < 1):
                raise ValueError(
                    "HASFL needs p_min in (0, 1), gamma > 0, and beta in [0, 1)"
                )
            if not (
                self.epsilon > 0
                and 0 < self.learning_rate_decay <= 1
                and self.minimum_learning_rate > 0
            ):
                raise ValueError(
                    "HASFL needs positive epsilon and learning-rate settings"
                )

        @property
        def base_rate(self) -> float:
            if self.p_min is not None:
                return self.p_min
            return 0.4 if self.reference == "paper" else 0.25

    @dataclass(kw_only=True)
    class Client(Sliced.Client):
        learning_rate_factor: float
        minimum_learning_rate: float

        def build_optimizer(self, *, learner: Any, model: nn.Module) -> Any:
            optimizer = super().build_optimizer(learner=learner, model=model)
            for group in optimizer.param_groups:
                group["lr"] = max(
                    self.minimum_learning_rate, group["lr"] * self.learning_rate_factor
                )
            return optimizer

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: HASFL.Config = config
        self.caps: dict[int, float] = {}
        self.allocations: dict[int, float] = {}
        self.heterogeneity: dict[int, float] = {}
        self.current_round = 0

    def setup(self, *, experiment: Any) -> None:
        super().setup(experiment=experiment)
        self.run_seed = experiment.runtime.seed

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        if not self.caps:
            rng = np.random.default_rng(self.run_seed + 1000)
            weights = self.config.proportions
            probabilities = (
                [weight / sum(weights) for weight in weights] if weights else None
            )
            self.caps = {
                client: float(rng.choice(self.config.model_rates, p=probabilities))
                for client in sorted(client_ids)
            }
            self.allocations = dict(self.caps)
            self.heterogeneity = dict.fromkeys(client_ids, 1.0)
        self.current_round = current_iteration
        selected = Traditional.select_clients(
            self, client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )
        self.rates = {client: self.allocations[client] for client in selected}
        return selected

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        return torch.arange(keep)

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        return {"train_samples": float(train_samples)}

    def client_update(self, *, worker: Any, job: Job) -> Result:
        config = worker.client_experiment(client_id=job.client_id).model
        sub_config = self.submodel_config(
            config=config, rate=job.downlink.scalars["model_rate"]
        )
        result: Result = worker.update(
            job=replace(job, state=replace(job.state, optimizer_state={})),
            client=self.Client(
                learning_rate_factor=self.config.learning_rate_decay
                ** job.operation_id[0],
                minimum_learning_rate=self.config.minimum_learning_rate,
            ),
            model_config=sub_config,
        )
        deltas = {
            name: tensor - job.downlink.tensors[name].to(tensor)
            for name, tensor in result.uplink.tensors.items()
            if tensor.is_floating_point()
        }
        return replace(
            result,
            state=replace(result.state, optimizer_state={}),
            uplink=replace(result.uplink, tensors=deltas),
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        updates = {}
        for name, value in global_params.items():
            if not value.is_floating_point():
                continue
            total = torch.zeros_like(value)
            counts = torch.zeros_like(value)
            for message in uplinks:
                delta = message.tensors[name]
                region = tuple(slice(size) for size in delta.shape)
                weight = message.scalars["train_samples"]
                total[region].add_(delta.to(value), alpha=weight)
                counts[region].add_(weight)
            updates[name] = total / counts.clamp_min(1)
        if (
            self.current_round >= self.config.warmup
            and self.current_round % self.config.adapt_interval == 0
        ):
            self.adapt(uplinks=uplinks, updates=updates)
        return {
            name: value + updates[name] if name in updates else value
            for name, value in global_params.items()
        }

    def adapt(self, *, uplinks: list[Message], updates: dict[str, Tensor]) -> None:
        assert self.layouts is not None
        names = tuple(name for name, _ in self.layouts.named_parameters())
        for message in uplinks:
            client = int(message.sender.split(":")[1])
            numerator = denominator = 0.0
            for name in names:
                delta = message.tensors[name]
                mean = updates[name][tuple(slice(size) for size in delta.shape)]
                numerator += (delta.to(mean) - mean).square().sum().item()
                denominator += mean.square().sum().item()
            estimate = numerator / (denominator + self.config.epsilon)
            self.heterogeneity[client] = (
                self.config.beta * self.heterogeneity[client]
                + (1 - self.config.beta) * estimate
            )
        mean = sum(self.heterogeneity.values()) / len(self.heterogeneity)
        if (
            self.current_round > 0
            and self.current_round % self.config.norm_interval == 0
            and mean > 0
        ):
            self.heterogeneity = {
                client: value / mean for client, value in self.heterogeneity.items()
            }
            mean = 1.0
        largest = max(self.caps.values())
        coverage = self.config.coverage
        if coverage is None:
            coverage = self.config.reference == "paper"
        self.allocations = {
            client: capacity
            if coverage and capacity == largest
            else min(
                capacity,
                self.config.base_rate
                + self.config.gamma
                * self.heterogeneity[client]
                / (mean + self.config.epsilon),
            )
            for client, capacity in self.caps.items()
        }
