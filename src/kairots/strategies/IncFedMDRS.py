"""Exact federated reservoir anomaly detection from summed covariances.

Title: Federated Learning with Reservoir State Analysis for Time Series Anomaly Detection
Authors: Nogami et al.
Venue: International Joint Conference on Neural Networks, 2025
DOI: 10.1109/ijcnn64981.2025.11228565
Preprint: arXiv:2502.05679v2
Code: https://github.com/Key5n/IncFed-MDRS/tree/c9c85ee208df741afc91cc986a1f7fca541e2610
ID: 18487
Family: Traditional
Tasks: Anomaly detection

Each client sends the covariance sum of its reservoir states; the server adds the sums, adds `delta I` once, inverts, and sends the inverse back.
The result equals `MDRS` fitted on all clients' states together, in one round and without gradients.
The authors' code adds `delta I` again for every client; the paper's equation is used here.

With more than one iteration the training series arrives in that many equal parts, in time order, one per round.
A client adds each part's covariance to the sum it keeps, so the last round equals one round on the whole series.
The reservoir state continues from one part to the next; the paper does not say.
Both messages hold `kept_nodes`² float64 values.
"""

from dataclasses import dataclass
from typing import Annotated, Any

import torch
from torch import Tensor

from kairots.limits import Range, check
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.Traditional import Traditional


class IncFedMDRS(Traditional):
    GROUP = "Federated"
    TASKS = ("AnomalyDetection",)
    MODELS = ("MDRS",)
    REQUIRES = {
        "task.name": ("AnomalyDetection",),
        "groups": ((),),
        "client_model": (None,),
        "model.name": ("MDRS",),
        "model.online": (False,),
        "learner.name": ("Stateless",),
        "learner.epochs": (0,),
        "training.name": ("Offline",),
        "data.view.name": ("Offline",),
        "data.augmentation": (None,),
        # A client left out of a round would be missing from the sum.
        "strategy.join_ratio": (1.0,),
    }

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "IncFedMDRS"
        # Parts of the training series; one arrives per round.
        iterations: Annotated[int, Range(low=1)] = 1

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.delta = 0.0

    def setup(self, *, experiment: Any) -> None:
        self.delta = experiment.model.delta

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        # The covariance does not depend on the global model.
        return Message(sender="server", receiver=f"client:{client_id}")

    @torch.no_grad()
    def client_update(self, *, worker: Any, job: Job) -> Result:
        if job.operation != "fit":
            raise ValueError("IncFedMDRS has no local fine-tuning")
        experiment = worker.client_experiment(client_id=job.client_id)
        input_length, output_length, offset_length = experiment.lengths()
        data = worker.client_data(client_id=job.client_id)
        task, view, _ = worker.components(client_id=job.client_id)
        model = get(category="models", name=experiment.model.name)(
            config=experiment.model
        )
        windows = data.splits["train"]
        part, parts = job.operation_id[0], self.config.iterations
        if len(windows) < parts:
            raise ValueError(
                f"{len(windows)} training windows cannot fill {parts} rounds"
            )
        first, last = (len(windows) * index // parts for index in (part, part + 1))
        nodes = model.config.kept_nodes
        covariance = job.state.extra.get(
            "covariance", torch.zeros(nodes, nodes, dtype=torch.float64)
        )
        model.state = job.state.extra.get("reservoir", model.state)
        steps = first * output_length
        for batch_x, batch_y in view.batches(
            values=data.values,
            windows=windows[first:last],
            input_length=input_length,
            output_length=output_length,
            offset_length=offset_length,
            batch_size=experiment.data.source.batch_size,
            shuffle=False,
            generator=torch.Generator(),
        ):
            _, series = task.prepare(
                batch_x=batch_x, batch_y=batch_y, output_length=output_length
            )
            states = model.states(series=series.flatten(0, 1))
            states = states[max(model.config.washout - steps, 0) :]
            steps += series.shape[0] * series.shape[1]
            covariance = covariance + states.T @ states
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors={"covariance": covariance},
            ),
            state=ClientState(
                version=job.state.version + 1,
                extra={"covariance": covariance, "reservoir": model.state},
            ),
            metrics={},
            train_samples=last - first,
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not uplinks:
            raise ValueError("IncFedMDRS requires nonempty client uplinks")
        shape = global_params["precision"].shape
        total = torch.zeros(shape, dtype=torch.float64)
        for message in uplinks:
            covariance = message.tensors["covariance"]
            if covariance.shape != shape or not torch.isfinite(covariance).all():
                raise ValueError("invalid IncFedMDRS covariance")
            total += covariance.cpu()
        ridge = self.delta * torch.eye(len(total), dtype=torch.float64)
        return {
            "precision": torch.cholesky_inverse(torch.linalg.cholesky(total + ridge))
        }

    def broadcast(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> list[Message]:
        return [
            Message(
                sender="server",
                receiver=message.sender,
                tensors={"precision": global_params["precision"]},
            )
            for message in uplinks
        ]
