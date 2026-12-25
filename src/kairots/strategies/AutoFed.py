"""Share only the part of a traffic model that turns a client's history into a prompt.

Title: AutoFed: Personalized Federated Traffic Prediction via Adaptive Prompt
Authors: Zhao et al.
Venue: arXiv preprint, 2025
DOI: 10.48550/arXiv.2512.24625
Preprint: arXiv:2512.24625v3
Code: https://github.com/RS2002/AutoFed/tree/1a0317f243cf72b38e2802474d49d9f013fb9e6f
ID: 20038
Family: Personalized
Tasks: Forecasting

Each client is a sensor network with its own number of sensors (one client group per network).
Clients send the denoiser and the linear maps of the adapter of the `AutoFed` model.
Everything else stays private: the sensor embedding, both encoders, the decoder, and the adapter's batch normalization with its statistics (FedBN).
The shared parameters do not depend on the number of sensors.

`reference` selects the published code or the paper's Algorithm 1 where they differ:

| | `"code"` | `"paper"` |
|---|---|---|
| Average | weighted by the clients' sensor counts | unweighted |
| First shared parameters | the average of the clients' own starts | the server's start |
| A client is scored with | its parameters after its own training | the last average and its private part |

The paper samples clients at random (`join_ratio`); its code uses all of them.
`share_norm` also averages batch normalization, the paper's ablation without FedBN.
The paper's setting is 50 rounds of one local epoch in batches of 128, with Adam at 0.001.
The code sets Adam's `epsilon` to 0.001, lowers the rate by 0.98 per epoch, and clips gradients at norm 5.
"""

from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
from torch import Tensor

from kairots.limits import check
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.Traditional import Traditional

SHARED = ("denoiser.", "adapter.")
NORM = "adapter.norm."
START = "start"


class AutoFed(Traditional):
    GROUP = "Personalized"
    TASKS = ("Forecasting",)
    MODELS = ("AutoFed",)
    REQUIRES = {"model.name": ("AutoFed",)}
    SERVER_SCORED = False

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "AutoFed"
        reference: Literal["code", "paper"] = "code"
        share_norm: bool = False

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: AutoFed.Config = config
        # The average of the clients' starts, until the first aggregation.
        self.start: dict[str, Tensor] | None = None

    @staticmethod
    def validate(*, experiment: Any) -> None:
        shapes = {
            (
                member.model.input_length,
                member.model.hidden,
                member.model.use_denoiser,
                len({name.rpartition("/")[2] for name in member.model.channel_names}),
                member.model.calendar_channels,
            )
            for member in experiment.groups or (experiment,)
        }
        if len(shapes) > 1:
            raise ValueError(
                "AutoFed clients need the same input length, hidden width, denoiser "
                "and features per sensor"
            )

    def sent(self, *, parameters: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            key: value
            for key, value in parameters.items()
            if key.startswith(SHARED)
            and (self.config.share_norm or not key.startswith(NORM))
        }

    # Client side.

    def initial_client_state(
        self, *, global_params: dict[str, Tensor], client_id: int, experiment: Any
    ) -> ClientState:
        """Weights of the client's own, drawn from its own seed."""
        with torch.random.fork_rng(devices=[]):
            # Seed 0 is the server's own draw.
            torch.manual_seed(experiment.runtime.seed + client_id + 1)
            model = get(category="models", name=experiment.model.name)(
                config=experiment.model
            )
        return ClientState(
            model_state={
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        )

    def client_parameters(
        self, *, global_params: dict[str, Tensor], state: ClientState
    ) -> dict[str, Tensor]:
        if self.config.reference == "code":
            return state.model_state
        return {**state.model_state, **self.sent(parameters=global_params)}

    def client_update(self, *, worker: Any, job: Job) -> Result:
        own = job.state.model_state
        if job.operation == START:
            tensors = self.sent(parameters=own)
            uplink = Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors=tensors,
            )
            result = Result(
                operation_id=job.operation_id,
                uplink=uplink,
                state=job.state,
                metrics={},
                train_samples=0,
            )
        else:
            start = {**own, **job.downlink.tensors}
            result = super().client_update(
                worker=worker,
                job=replace(job, state=replace(job.state, model_state=start)),
            )
        if self.config.reference == "code":
            result.uplink = replace(
                result.uplink, scalars={"sensors": float(len(own["embedding"]))}
            )
        return result

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """The client keeps a copy of what it sends: it is scored with it."""
        return self.sent(parameters=parameters), parameters

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """`client_update` adds the sensor count; the paper's average needs none."""
        return {}

    # Server side.

    def prepare_round(self, *, query: Any) -> None:
        """The code averages the clients' own starts before the first training."""
        if self.config.reference == "code" and self.start is None:
            answers = query(operation=START, tensors={})
            self.start = self.average(uplinks=[answer.uplink for answer in answers])

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors=self.start or self.sent(parameters=global_params),
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        # Empty, not None: the clients' starts are asked for once.
        self.start = {}
        return {**global_params, **self.average(uplinks=uplinks)}

    def average(self, *, uplinks: list[Message]) -> dict[str, Tensor]:
        counts = [message.scalars.get("sensors", 1.0) for message in uplinks]
        return {
            key: torch.stack(
                [
                    message.tensors[key] * (count / sum(counts))
                    for message, count in zip(uplinks, counts, strict=True)
                ]
            ).sum(0)
            for key in uplinks[0].tensors
        }
