"""Persistent Ray actor pool with one object reference per client dataset."""

import os
from dataclasses import dataclass, replace
from typing import Any

import ray
import torch
from torch import Tensor

from kairots.config.schema import Experiment
from kairots.data.contracts import ClientRecord
from kairots.registry import registered
from kairots.runtime.contracts import Job, Result
from kairots.runtime.device import gpu_share
from kairots.runtime.executors.base import Executor
from kairots.runtime.worker import Worker


@dataclass(kw_only=True)
class Ray:
    REMOTE = True
    experiment: Experiment
    actors: list[Any]
    owners: dict[int, int]
    initialized_here: bool

    @dataclass(kw_only=True)
    class Config(Executor.Config):
        name: str = "Ray"

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.device == "multi_cuda" and self.num_gpus == 0:
                # Each worker holds its share of the visible GPUs; resolving it here
                # records the share in the run's config.
                self.num_gpus = gpu_share(
                    visible=torch.cuda.device_count(),
                    workers=self.num_workers,
                    requested=0.0,
                )
            if self.device == "cuda" and self.num_gpus == 0:
                raise ValueError("Ray with runtime.device='cuda' needs num_gpus > 0")
            if self.device == "cpu" and self.num_gpus > 0:
                raise ValueError("Ray with runtime.device='cpu' needs num_gpus=0")
            if self.device == "mps" and self.num_gpus > 0:
                # Ray has no MPS resource; workers select MPS in-process.
                raise ValueError("Ray with runtime.device='mps' needs num_gpus=0")

    def __init__(self, *, experiment: Experiment, worker: Worker) -> None:
        self.experiment = experiment
        self.initialized_here = not ray.is_initialized()
        if self.initialized_here:
            os.environ.setdefault("RAY_AUTH_MODE", "disabled")
            raylet = getattr(ray, "_raylet", None)
            config = getattr(raylet, "Config", None)
            if config is not None:
                config.initialize("")
            loader = getattr(raylet, "AuthenticationTokenLoader", None)
            if loader is not None:
                loader.instance().reset_cache()
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                num_cpus=max(experiment.runtime.num_workers, 1),
            )
        num_gpus = experiment.runtime.num_gpus
        if getattr(experiment.runtime, "device", "auto") == "multi_cuda":
            # Each worker holds its share of the visible GPUs, so clients train in parallel across them.
            num_gpus = gpu_share(
                visible=torch.cuda.device_count(),
                workers=experiment.runtime.num_workers,
                requested=num_gpus,
            )
            if num_gpus <= 0:
                raise RuntimeError(
                    "runtime.device='multi_cuda' found no CUDA GPU for the Ray workers"
                )
        remote_worker = ray.remote(num_gpus=num_gpus)(Worker)
        self.actors = [
            remote_worker.remote(
                experiment=worker.experiment,
                strategy=worker.strategy,
                task=worker.task,
                learner_type=worker.learner_type,
                loss_function=worker.loss_function,
                view=worker.view,
                registered=registered(),
            )
            for _ in range(experiment.runtime.num_workers)
        ]
        self.owners: dict[int, int] = {}

    def cache_client(self, *, client_id: int, data: ClientRecord) -> None:
        # Every actor knows every record (paths only; values load on first use), so a
        # pooled job (Centralized) can read all clients wherever it runs.
        self.owners[client_id] = client_id % len(self.actors)
        record = ray.put(data)
        for actor in self.actors:
            actor.cache_client.remote(client_id=client_id, data=record)

    def execute(self, *, jobs: list[Job], broadcast: dict[str, Tensor]) -> list[Result]:
        broadcast_ref = ray.put(broadcast)
        futures = []
        for job in jobs:
            owner = self.owners[job.client_id]
            # Only tensors that are not the broadcast ones (per-client extras) travel
            # with the job; every other field (scalars, ...) is kept.
            light_job = replace(
                job,
                downlink=replace(
                    job.downlink,
                    tensors={
                        key: value
                        for key, value in job.downlink.tensors.items()
                        if broadcast.get(key) is not value
                    },
                ),
            )
            futures.append(
                self.actors[owner].execute.remote(
                    job=light_job,
                    # An empty downlink (local-only) stays empty.
                    broadcast=broadcast_ref if job.downlink.tensors else None,
                )
            )
        return list(ray.get(futures))

    def close(self) -> None:
        for actor in self.actors:
            ray.kill(actor)
        if self.initialized_here:
            ray.shutdown()
