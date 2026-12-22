"""Aggregate quantized model updates after periodic local training.

Title: FedPAQ: A Communication-Efficient Federated Learning Method with Periodic Averaging and Quantization
Authors: Reisizadeh et al.
Venue: International Conference on Artificial Intelligence and Statistics, 2020
DOI: none
Preprint: arXiv:1909.13014v4
Code: none
ID: 23
Family: Quantized > RealQuantized
Tasks: Classification
Published: https://proceedings.mlr.press/v108/reisizadeh20a.html

`local_steps` sets the length of Algorithm 1's local SGD period.
`participants` sets the count for uniform client selection.
Without them, `learner.epochs`, `learner.batches_per_epoch` and `strategy.join_ratio` apply.
It requires the `Gradient` learner, SGD with zero momentum and weight decay, and a constant learning rate.
An upload bills a sign bit and `ceil(log2(levels + 1))` magnitude bits per value plus a 32-bit norm.
The paper leaves the bit layout and the handling of model buffers unspecified.
"""

import math
import random
from dataclasses import dataclass, replace
from typing import Annotated, Any

import torch
from torch import Tensor

from kairots.limits import Range, check
from kairots.runtime.contracts import Job, Result
from kairots.strategies.RealQuantized import RealQuantized


class FedPAQ(RealQuantized):
    GROUP = "Federated"
    REQUIRES = {
        "learner.name": ("Gradient",),
        "learner.optimizer.name": ("SGD",),
        "scheduler.name": ("Constant",),
    }

    @dataclass(kw_only=True)
    class Config(RealQuantized.Config):
        name: str = "FedPAQ"
        levels: Annotated[int, Range(low=0)] = 8
        # None retains pre-0.0.8 behavior for existing configs.
        local_steps: int | None = None
        # None retains the existing join_ratio-based selection behavior.
        participants: int | None = None

        def __post_init__(self) -> None:
            check(self)
            if self.local_steps is not None and (
                isinstance(self.local_steps, bool)
                or not isinstance(self.local_steps, int)
                or self.local_steps < 1
            ):
                raise ValueError("FedPAQ local_steps must be >= 1")
            if self.participants is not None and (
                isinstance(self.participants, bool)
                or not isinstance(self.participants, int)
                or self.participants < 1
            ):
                raise ValueError("FedPAQ participants must be >= 1")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    @staticmethod
    def validate(*, experiment: Any) -> None:
        optimizer = experiment.learner.optimizer
        if optimizer.momentum != 0 or optimizer.weight_decay != 0:
            raise ValueError("FedPAQ requires SGD with zero momentum and weight_decay")

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        participants = self.config.participants
        if participants is None:
            return super().select_clients(
                client_ids=client_ids, current_iteration=current_iteration, seed=seed
            )
        if participants > len(client_ids):
            raise ValueError(
                f"FedPAQ participants ({participants}) exceeds available clients "
                f"({len(client_ids)})"
            )
        return sorted(random.Random(seed).sample(client_ids, participants))

    def client_update(self, *, worker: Any, job: Job) -> Result:
        job = replace(
            job,
            local_steps=self.config.local_steps,
            state=replace(job.state, optimizer_state={}, scheduler_state={}),
        )
        return super().client_update(worker=worker, job=job)

    def quantize(self, *, vector: Tensor, generator: torch.Generator) -> Tensor:
        levels = self.config.levels
        norm = vector.norm()
        if levels == 0 or norm == 0:
            return vector
        scaled = vector.abs() / norm * levels
        lower = scaled.floor()
        noise = torch.rand(vector.shape, generator=generator).to(vector.device)
        level = lower + (noise < scaled - lower)
        return norm * vector.sign() * level / levels

    def encoded_bytes(self, *, numel: int) -> int | None:
        if self.config.levels == 0:
            return None
        # Magnitudes 0..levels: levels + 1 values.
        magnitude_bits = math.ceil(math.log2(self.config.levels + 1))
        return math.ceil((numel * (magnitude_bits + 1) + 32) / 8)
