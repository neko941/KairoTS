"""Exchange the best random kernels of every client instead of sharing one fixed set.

Title: Federated Time Series Classification with ROCKET features
Authors: Casella et al.
Venue: European Symposium on Artificial Neural Networks, 2024
DOI: 10.14428/esann/2024.es2024-61
Preprint: none
Code: https://github.com/MatthiasJakobs/FROCKS/tree/9e0547e33c110adda48097df0a9b94d929ed7cb9
ID: 803302
Family: Traditional
Tasks: Classification

With K kernels and C clients, client c starts with the seeds cK to (c+1)K - 1.
Each round a client fits logistic regression on its kernels' features and sends the K // C kernels with the largest absolute weight, as seeds and weights.
The server keeps every kernel it receives, averages the weights of a kernel that several clients sent, and sends the result back.
The run ends when kernels and weights stay the same for two rounds, or after `iterations` rounds.

The paper does not mention the intercept.
The authors' code adds the clients' intercepts to the previous global one and divides by C, so part of the old value is carried over; this is kept.
The number of kernels to send goes down as one scalar, because a client does not know C.
The paper's naive form is the `FROCKS` model with shared kernels under `FedAvg`.
"""

from dataclasses import dataclass, replace
from typing import Annotated, Any

import torch
from torch import Tensor
from torch.nn.functional import pad

from kairots.limits import Range, check
from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.Traditional import Traditional


class FROCKS(Traditional):
    GROUP = "Federated"
    TASKS = ("Classification",)
    MODELS = ("FROCKS",)
    REQUIRES = {
        "groups": ((),),
        "client_model": (None,),
        "training.name": ("Offline",),
        "model.name": ("FROCKS",),
        "model.kernels": ("selected",),
        "learner.name": ("Estimator",),
        "learner.epochs": (1,),
        # K // C kernels per client is defined for all clients.
        "strategy.join_ratio": (1.0,),
    }

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FROCKS"
        iterations: Annotated[int, Range(low=1)] = 100

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.num_kernels = 0
        self.first_seed = 0
        self.sent = 0
        self.started = False

    def setup(self, *, experiment: Any) -> None:
        self.num_kernels = experiment.model.num_kernels
        self.first_seed = experiment.model.first_seed

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        self.sent = self.num_kernels // len(client_ids)
        if not self.sent:
            raise ValueError(
                f"{self.num_kernels} kernels cannot be shared by {len(client_ids)} clients"
            )
        return sorted(client_ids)

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        filled = global_params["seeds"] >= 0
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            # Before the first aggregation there is no global model to send.
            tensors={
                "seeds": global_params["seeds"][filled],
                "weight": global_params["weight"][filled],
                "bias": global_params["bias"],
            }
            if self.started
            else {},
            scalars={"sent": self.sent},
        )

    def client_update(self, *, worker: Any, job: Job) -> Result:
        if job.operation != "fit":
            return super().client_update(worker=worker, job=job)
        experiment = worker.client_experiment(client_id=job.client_id)
        size = experiment.model.num_kernels
        tensors = job.downlink.tensors
        if tensors:
            tensors = self.padded(tensors=tensors, size=size)
        else:
            first = experiment.model.first_seed + job.client_id * size
            tensors = {
                "seeds": first + torch.arange(size),
                "weight": torch.zeros(size),
                "bias": torch.zeros(1),
            }
        # A copy: the message that crossed the network is billed as it was sent.
        result = super().client_update(
            worker=worker,
            job=replace(job, downlink=replace(job.downlink, tensors=tensors)),
        )
        fitted = result.uplink.tensors
        score = fitted["weight"].abs().masked_fill(fitted["seeds"] < 0, -1.0)
        best = score.topk(int(job.downlink.scalars["sent"])).indices
        result.uplink = Message(
            sender=result.uplink.sender,
            receiver=result.uplink.receiver,
            tensors={
                "seeds": fitted["seeds"][best],
                "weight": fitted["weight"][best],
                "bias": fitted["bias"],
            },
        )
        return result

    @staticmethod
    def padded(*, tensors: dict[str, Tensor], size: int) -> dict[str, Tensor]:
        """Fill the model's `size` places; empty ones hold seed -1 and weight 0."""
        empty = (0, size - len(tensors["seeds"]))
        return {
            "seeds": pad(tensors["seeds"], empty, value=-1),
            "weight": pad(tensors["weight"], empty),
            "bias": tensors["bias"],
        }

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not uplinks:
            raise ValueError("FROCKS requires nonempty client uplinks")
        seeds, places = torch.cat(
            [message.tensors["seeds"] for message in uplinks]
        ).unique(return_inverse=True)
        weights = torch.cat([message.tensors["weight"] for message in uplinks])
        total = torch.zeros(len(seeds), dtype=weights.dtype)
        average = total.index_add(0, places, weights) / places.bincount()
        intercepts = torch.stack([message.tensors["bias"] for message in uplinks])
        # The model's own start value is not a previous intercept.
        previous = global_params["bias"] if self.started else torch.zeros(1)
        updated = self.padded(
            tensors={
                "seeds": seeds,
                "weight": average,
                "bias": (previous + intercepts.sum(dim=0)) / len(uplinks),
            },
            size=self.num_kernels,
        )
        # NumPy's `isclose` rule, as in the authors' code.
        self.finished = (
            self.started
            and torch.equal(updated["seeds"], global_params["seeds"])
            and torch.allclose(global_params["weight"], updated["weight"])
        )
        self.started = True
        return updated
