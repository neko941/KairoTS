"""Keep the trend modules of clients with unlike datasets close to a shared one.

Title: Federated Foundation Models on Heterogeneous Time Series
Authors: Chen et al.
Venue: AAAI Conference on Artificial Intelligence, 2025
DOI: none
Preprint: arXiv:2412.08906v1
Code: https://github.com/shengchaochen82/FFTS/tree/19def0872f382b7a8d382fa920d51c239c2099b5
ID: 4469
Family: Traditional
Tasks: Forecasting, Imputation, Anomaly detection

Each dataset is a client, and the clients pretrain one model by reconstructing hidden points.
The model's trend-awareness modules hold what unlike datasets share, so both sides align them.

- **Client:** the loss adds `alignment_weight` times the squared distance between its trend modules and the received ones.
- **Server:** the models are averaged by window count, and the trend modules move only the share `server_share` from the earlier ones to the average.

The paper prints the server's alignment as a second penalty and no update rule; the rule is the code's.

With `reference: "code"` the client's distance is the mean, not the sum, over each parameter tensor, times a second factor of 0.01.
The published code sets `alignment_weight` to 0.01 there.
Its server also weighs the trend modules with window counts in a shuffled client order; here every client keeps its own count.

The ablation without alignment is `alignment_weight: 0` with `server_share: 1`, which is FedAvg.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn

from kairots.limits import Range, check
from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.base import Strategy
from kairots.strategies.Traditional import Traditional

# The name of the module inside every encoder layer of the model.
TREND = ".trend."


class FFTS(Traditional):
    GROUP = "Federated"
    MODELS = ("FFTS",)

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FFTS"
        join_ratio: float = 0.5
        reference: Literal["paper", "code"] = "paper"
        # The paper's lambda.
        alignment_weight: Annotated[float, Range(low=0.0)] = 0.1
        # official code: the paper gives no server update.
        server_share: Annotated[float, Range(low=0.0, high=1.0)] = 0.5

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FFTS.Config = config

    @dataclass(kw_only=True)
    class Client(Strategy.Client):
        reference: str
        alignment_weight: float

        def proximal_term(
            self, *, model: nn.Module, reference_parameters: dict[str, Tensor]
        ) -> Tensor:
            total = torch.zeros((), device=next(model.parameters()).device)
            for name, parameter in model.named_parameters():
                if TREND in name:
                    earlier = reference_parameters[name].to(parameter.device)
                    gaps = (parameter - earlier).square()
                    total = total + (
                        gaps.sum() if self.reference == "paper" else 0.01 * gaps.mean()
                    )
            return self.alignment_weight * total

    def client_update(self, *, worker: Any, job: Job) -> Result:
        client = self.Client(
            reference=self.config.reference,
            alignment_weight=self.config.alignment_weight,
        )
        return worker.update(job=job, client=client)

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        share = self.config.server_share
        averages = super().aggregate(uplinks=uplinks, global_params=global_params)
        return {
            key: (1.0 - share) * global_params[key].to(value.device) + share * value
            if TREND in key
            else value
            for key, value in averages.items()
        }
