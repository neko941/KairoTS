"""Share the encoder while every node keeps its own forecasting head.

Title: Time-FFM: Towards LM-Empowered Federated Foundation Model for Time Series Forecasting
Authors: Liu et al.
Venue: NeurIPS 2024
DOI: 10.52202/079017-2996
Preprint: arXiv:2405.14252v4
Code: https://github.com/yuppielqx/Time-FFM/tree/cd9b90c52366100ab91dbbf15861b501ca7fdd26
ID: 1750
Family: Personalized, Heterogeneous
Tasks: Forecasting

The paper links only an anonymous artifact; the Code link is the public reference repository.

The server keeps the global encoder (the model's `shared.` parameters: alignment, prototype projection, prompt selection and prompt out-projection).
Each node keeps its own prediction head (`head.`), initialized from its own seed and never sent (paper Sec. 3.3).
Each round the server samples `join_ratio` of the nodes (paper: all) and sends them the global encoder.
A selected node trains its assembled model and returns the encoder.
The server averages the encoders with weight `1/|S|` (Algorithm 1); `weighted` uses sample counts instead.
`personalized_head=False` also shares and aggregates the head (Appendix A.4 "w/o personalized head").
`communicate=False` shares nothing, so each node trains alone (Appendix A.6).
The GPT-2 backbone is frozen and is not part of any state.

Nodes may differ in lengths and channels: the head and the patch count are local, so only the encoder shapes must agree.
There is no complete server model, so clients are scored only with their own (`personalization_*`).
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from kairots.models.TimeFFM import SHARED
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Message
from kairots.strategies.Traditional import Traditional


class TimeFFM(Traditional):
    GROUP = "Personalized"
    MODELS = ("TimeFFM",)
    SERVER_SCORED = False

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "TimeFFM"
        join_ratio: float = 1.0
        weighted: bool = False
        communicate: bool = True
        personalized_head: bool = True

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def _shared(self, *, key: str) -> bool:
        if key.startswith(SHARED):
            return True
        return not self.config.personalized_head and key.startswith("head.")

    def initial_client_state(
        self, *, global_params: dict[str, Tensor], client_id: int, experiment: Any
    ) -> ClientState:
        """The node's own head, drawn from its own seed."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(experiment.runtime.seed + client_id)
            model = get(category="models", name=experiment.model.name)(
                config=experiment.model
            )
        state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if not (self.config.communicate and self._shared(key=key))
        }
        return ClientState(model_state=state)

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors={
                key: value
                for key, value in global_params.items()
                if self.config.communicate and self._shared(key=key)
            },
        )

    def client_parameters(
        self, *, global_params: dict[str, Tensor], state: ClientState
    ) -> dict[str, Tensor]:
        return {
            **{
                key: value
                for key, value in global_params.items()
                if self.config.communicate and self._shared(key=key)
            },
            **state.model_state,
        }

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        uplink = {
            key: value
            for key, value in parameters.items()
            if self.config.communicate and self._shared(key=key)
        }
        kept = {key: value for key, value in parameters.items() if key not in uplink}
        return uplink, kept

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        if self.config.weighted and tensors:
            return Traditional.uplink_scalars(
                self, tensors=tensors, train_samples=train_samples
            )
        return {}

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not any(message.tensors for message in uplinks):
            return global_params
        if self.config.weighted:
            shared = Traditional.aggregate(
                self, uplinks=uplinks, global_params=global_params
            )
        else:
            keys = tuple(uplinks[0].tensors)
            shared = {
                key: torch.stack([message.tensors[key] for message in uplinks]).mean(
                    dim=0
                )
                for key in keys
            }
        return {**global_params, **shared}
