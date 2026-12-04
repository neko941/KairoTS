"""Share selected forecasting modules while keeping node-specific projections local.

Title: PiXTime: A Model for Federated Time Series Forecasting with Heterogeneous Data across Nodes
Authors: Zhou et al.
Venue: preprint
DOI: none
Preprint: arXiv:2601.05613v2
Code: https://github.com/WearTheClo/PiXTime/tree/564c6464c31f83076c8f811a81f3a85a6db45dea
ID: 2456
Family: Proximal, Heterogeneous
Tasks: Forecasting

The server keeps the shared modules (VE Table, Auxiliary Encoder, Target Decoder: the model's `shared.` parameters).
Each node initializes its local modules (Patch Embedding, VELinear, Projection Head) from its own seed and never sends them.
Each round the server samples `join_ratio` of the nodes (paper: 50%) and sends them the shared modules.
A selected node trains its assembled model and returns the shared part.
The server averages the shared parts with weight `1/|S|` (Algorithm 1); `weighted` uses sample counts instead.
`communicate=False` keeps every module local, so each node trains alone (Fig. 4 "Single").
`mu > 0` adds the FedProx term the paper uses for non-IID networks (mu 0.1), anchored on the round start of every parameter.

Nodes may differ in lengths, patch length and auxiliary channels: client groups set them, since only the shared shapes must agree.
There is no complete server model, so clients are scored only with their own (`personalization_*`).
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from kairots.models.PiXTime import SHARED
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Message
from kairots.strategies.Heterogeneous import Heterogeneous
from kairots.strategies.Proximal import Proximal
from kairots.strategies.Traditional import Traditional


class PiXTime(Proximal, Heterogeneous):
    GROUP = "Personalized"
    MODELS = ("PiXTime",)
    SERVER_SCORED = False

    @dataclass(kw_only=True)
    class Config(Proximal.Config, Heterogeneous.Config):
        name: str = "PiXTime"
        join_ratio: float = 0.5
        mu: float = 0.0
        weighted: bool = False
        communicate: bool = True

    def __init__(self, *, config: Config) -> None:
        self.config = config
        # Proximal declares `config` as its own Config; this alias keeps the full type.
        self.options = config

    def initial_client_state(
        self, *, global_params: dict[str, Tensor], client_id: int, experiment: Any
    ) -> ClientState:
        """The node's own local modules, drawn from its own seed."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(experiment.runtime.seed + client_id)
            model = get(category="models", name=experiment.model.name)(
                config=experiment.model
            )
        return ClientState(
            model_state={
                key: value.detach().clone()
                for key, value in model.state_dict().items()
                if not (self.options.communicate and key.startswith(SHARED))
            }
        )

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors={
                key: value
                for key, value in global_params.items()
                if self.options.communicate and key.startswith(SHARED)
            },
        )

    def client_parameters(
        self, *, global_params: dict[str, Tensor], state: ClientState
    ) -> dict[str, Tensor]:
        return {
            **{
                key: value
                for key, value in global_params.items()
                if key.startswith(SHARED)
            },
            **state.model_state,
        }

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        uplink = {
            key: value
            for key, value in parameters.items()
            if self.options.communicate and key.startswith(SHARED)
        }
        kept = {key: value for key, value in parameters.items() if key not in uplink}
        return uplink, kept

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        if self.options.weighted:
            return Traditional.uplink_scalars(
                self, tensors=tensors, train_samples=train_samples
            )
        return {}

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not uplinks[0].tensors:
            return global_params
        if self.options.weighted:
            shared = Traditional.aggregate(
                self, uplinks=uplinks, global_params=global_params
            )
        else:
            shared = {
                key: torch.stack([message.tensors[key] for message in uplinks]).mean(
                    dim=0
                )
                for key in uplinks[0].tensors
            }
        return {**global_params, **shared}
