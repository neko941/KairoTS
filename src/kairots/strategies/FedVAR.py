"""Share a low-rank autoregression between clients through noisy gradients; keep sparse deviations local.

Title: Private Federated Learning for High-dimensional Time Series
Authors: Chen and Zhu
Venue: preprint
DOI: none
Preprint: arXiv:2604.07135v2
Code: https://github.com/CKKQ/FL-VAR/tree/ba8490523909b641fad9433e21cc410e91fa7f1c
ID: 7884
Family: Personalized
Tasks: Forecasting

The paper calls the method Fed-VAR; each client forecasts with `common` + its own `deviation` (model `VAR`).
Every round but the last improves `common`: a client sends its gradient, projected on the low-rank tangent space.
The server takes a step along the weighted sum and cuts the result back to `rank`.
In the last round each client receives the final `common` and fits its deviation by FISTA; nothing is sent back.
The paper uses 10 log(T) rounds for `common`, with T the training steps of all clients together.

With `private`, a client adds Gaussian noise of standard deviation `sensitivity` sqrt(2 ln(1.25 / `delta`)) / `epsilon`.
It is added before the projection, and the guarantee is per round.

The first round first asks the clients for what the options need:

- `rank` null: each client fits both parts alone and sends the rank it finds; the most common one is used.
- `start` "largest_client": the client with the most rows sends its own low-rank part, as in the paper.
- `cap_step`: every client sends its lag covariance, and the step never exceeds 1 / its largest eigenvalue.

These answers carry no noise, so the privacy guarantee does not cover them.
The authors' code starts from zeros with a fixed rank; its step cap is not in the paper.
"""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import torch
from torch import Tensor

from kairots.layers.VectorAutoregression import (
    bic,
    fit_deviation,
    project_tangent,
    regression_rows,
    series_mean,
    truncate_rank,
)
from kairots.limits import Range, check
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.Traditional import Traditional


class FedVAR(Traditional):
    GROUP = "Personalized"
    TASKS = ("Forecasting",)
    MODELS = ("VAR",)
    REQUIRES = {
        "task.name": ("Forecasting",),
        "groups": ((),),
        "client_model": (None,),
        "model.name": ("VAR",),
        "model.estimator": ("low_rank_sparse",),
        "learner.name": ("Stateless",),
        "learner.epochs": (0,),
        "training.name": ("Offline",),
        "data.view.name": ("Offline",),
        "data.augmentation": (None,),
        "task.calendar": ((),),
        "task.target_channels": ((),),
        "evaluation.name": ("Frozen",),
        "evaluation.finetune_epochs": (0,),
        # A client left out of the last round would have no deviation.
        "strategy.join_ratio": (1.0,),
    }

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FedVAR"
        # Rounds for `common`, plus one for the deviations.
        iterations: Annotated[int, Range(low=2)] = 51
        rank: Annotated[int | None, Range(low=1)] = None
        start: Literal["largest_client", "zeros"] = "largest_client"
        weighting: Literal["samples", "uniform"] = "samples"
        step_size: Annotated[float, Range(low=0, low_open=True)] = 0.1
        cap_step: bool = True
        private: bool = False
        epsilon: Annotated[float, Range(low=0, low_open=True)] = 3.0
        delta: Annotated[float, Range(low=0, high=1, low_open=True, high_open=True)] = (
            1e-5
        )
        # One value, or one per round for `common`.
        sensitivity: tuple[float, ...] = (1.0,)
        # L1 penalties on a deviation: a grid for `selection`, or one per client.
        deviation_penalties: tuple[float, ...] = (0.05,)
        selection: Literal["bic", "validation", "per_client"] = "bic"
        validation_fraction: Annotated[float, Range(low=0, high=0.5)] = 0.2
        deviation_steps: Annotated[int, Range(low=1)] = 500
        # None: 1 / the largest curvature of the client's loss.
        deviation_step_size: Annotated[float | None, Range(low=0, low_open=True)] = None

        def __post_init__(self) -> None:
            check(self)
            if len(self.sensitivity) not in (1, self.iterations - 1):
                raise ValueError(
                    "sensitivity needs one value or one per round for `common` "
                    f"({self.iterations - 1})"
                )
            if min(self.sensitivity) <= 0:
                raise ValueError("sensitivity must be > 0")
            if not self.deviation_penalties or min(self.deviation_penalties) < 0:
                raise ValueError("deviation_penalties needs values >= 0")

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.rank = config.rank
        self.step_size = config.step_size
        # Set until the first aggregation, when it differs from the model's zeros.
        self.start: Tensor | None = None
        self.prepared = False

    def prepare_round(self, *, query: Any) -> None:
        config = self.config
        if self.prepared:
            return
        self.prepared = True
        if config.rank is None or config.cap_step or config.start == "largest_client":
            answers = query(operation="describe", tensors={})
            uplinks = [answer.uplink for answer in answers]
            counts = [message.scalars["train_samples"] for message in uplinks]
            if config.rank is None:
                ranks = Counter(int(message.scalars["rank"]) for message in uplinks)
                # Ties go to the smaller rank.
                self.rank = max(1, min(ranks, key=lambda rank: (-ranks[rank], rank)))
            if config.cap_step:
                total = sum(message.tensors["covariance"].cpu() for message in uplinks)
                largest = torch.linalg.matrix_norm(2 / sum(counts) * total, ord=2)
                self.step_size = min(config.step_size, 1 / (largest.item() + 1e-12))
            if config.start == "largest_client":
                largest_client = answers[counts.index(max(counts))].operation_id[1]
                for answer in query(
                    operation="initialize",
                    tensors={"client": torch.tensor(largest_client)},
                ):
                    self.start = answer.uplink.tensors.get("common", self.start)

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        assert self.rank is not None
        common = global_params["common"] if self.start is None else self.start
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors={"common": common},
            scalars={"rank": self.rank},
        )

    def client_update(self, *, worker: Any, job: Job) -> Result:
        experiment = worker.client_experiment(client_id=job.client_id)
        rows, steps, mean = client_rows(worker=worker, client_id=job.client_id)
        kept = {"mean": mean}
        tensors: dict[str, Tensor] = {}
        scalars = {"train_samples": float(len(rows))}
        received = job.downlink.tensors
        config = self.config
        if job.operation in ("describe", "initialize"):
            model = get(category="models", name="VAR")(config=experiment.model)
            if job.operation == "initialize":
                scalars = {}
                if int(received["client"]) == job.client_id:
                    tensors["common"], _ = model.decompose(rows=rows, steps=steps)
            else:
                if config.cap_step:
                    tensors["covariance"] = rows.T @ rows
                if config.rank is None:
                    common, _ = model.decompose(rows=rows, steps=steps)
                    scalars["rank"] = model.rank(common=common, count=len(rows))
        elif job.operation_id[0] < config.iterations - 1:
            common = received["common"].cpu()
            gradient = 2 / len(rows) * rows.T @ (rows @ common - steps)
            if config.private:
                sensitivity = config.sensitivity[
                    min(job.operation_id[0], len(config.sensitivity) - 1)
                ]
                scale = math.sqrt(2 * math.log(1.25 / config.delta)) / config.epsilon
                gradient = gradient + sensitivity * scale * torch.randn(
                    gradient.shape,
                    dtype=gradient.dtype,
                    generator=torch.Generator().manual_seed(job.seed),
                )
            tensors["gradient"] = project_tangent(
                matrix=gradient, base=common, rank=int(job.downlink.scalars["rank"])
            )
        else:
            scalars = {}
            kept["deviation"] = self.fit_deviation(
                rows=rows,
                steps=steps,
                common=received["common"].cpu(),
                client_id=job.client_id,
            )
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors=tensors,
                scalars=scalars,
            ),
            state=ClientState(version=job.state.version + 1, model_state=kept),
            metrics={},
            train_samples=len(rows),
        )

    def fit_deviation(
        self, *, rows: Tensor, steps: Tensor, common: Tensor, client_id: int
    ) -> Tensor:
        config = self.config
        penalties = config.deviation_penalties

        def fit(*, count: int, penalty: float) -> Tensor:
            return fit_deviation(
                rows=rows[:count],
                steps=steps[:count],
                common=common,
                penalty=penalty,
                iterations=config.deviation_steps,
                step_size=config.deviation_step_size,
            )

        if len(penalties) == 1:
            return fit(count=len(rows), penalty=penalties[0])
        if config.selection == "per_client":
            if client_id >= len(penalties):
                raise ValueError("deviation_penalties needs one value per client")
            return fit(count=len(rows), penalty=penalties[client_id])
        kept = len(rows)
        if config.selection == "validation":
            held = math.ceil(kept * config.validation_fraction)
            kept -= max(held, 5) if kept >= 10 else held
            if kept < 5 or kept == len(rows):
                raise ValueError(
                    "FedVAR has too few training rows for a validation part"
                )
        scores = []
        for penalty in penalties:
            deviation = fit(count=kept, penalty=penalty)
            if config.selection == "validation":
                error = steps[kept:] - rows[kept:] @ (common + deviation)
                scores.append(error.square().mean().item())
            else:
                scores.append(
                    bic(
                        rows=rows,
                        steps=steps,
                        weights=common + deviation,
                        freedom=int((deviation.abs() > 1e-8).sum()),
                    )
                )
        best = penalties[scores.index(min(scores))]
        return fit(count=len(rows), penalty=best)

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not uplinks:
            raise ValueError("FedVAR requires nonempty client uplinks")
        if not uplinks[0].tensors:
            return global_params
        assert self.rank is not None
        common = global_params["common"] if self.start is None else self.start
        counts = [message.scalars["train_samples"] for message in uplinks]
        if self.config.weighting == "uniform":
            counts = [1.0] * len(uplinks)
        step = torch.zeros_like(common, device="cpu")
        for count, message in zip(counts, uplinks, strict=True):
            step += count / sum(counts) * message.tensors["gradient"].cpu()
        # From here on the global model holds the shared part.
        self.start = None
        return {
            **global_params,
            "common": truncate_rank(
                matrix=common.cpu() - self.step_size * step, rank=self.rank
            ),
        }


def client_rows(*, worker: Any, client_id: int) -> tuple[Tensor, Tensor, Tensor]:
    """A client's centered lag rows, centered next steps and training mean."""
    experiment = worker.client_experiment(client_id=client_id)
    input_length, output_length, offset_length = experiment.lengths()
    data = worker.client_data(client_id=client_id)
    _, view, _ = worker.components(client_id=client_id)
    batches = list(
        view.batches(
            values=data.values,
            windows=data.splits["train"],
            input_length=input_length,
            output_length=output_length,
            offset_length=offset_length,
            batch_size=experiment.data.source.batch_size,
            shuffle=False,
            generator=torch.Generator(),
        )
    )
    if not batches:
        raise ValueError("FedVAR requires nonempty training windows")
    batch_x = torch.cat([batch[0] for batch in batches]).cpu().double()
    batch_y = torch.cat([batch[1] for batch in batches]).cpu().double()
    mean = series_mean(batch_x=batch_x, batch_y=batch_y)
    rows, steps = regression_rows(batch_x=batch_x - mean, batch_y=batch_y - mean)
    return rows, steps, mean
