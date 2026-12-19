"""Run FjORD's extended Federated Dropout baselines: per-tier random dropout, or FjORD reaching one tier up.

Title: FjORD: Fair and Accurate Federated Learning under heterogeneous targets with Ordered Dropout
Authors: Horváth et al.
Venue: Conference on Neural Information Processing Systems, 2021
DOI: none
Preprint: arXiv:2102.13451v5
Code: none
ID: none
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification, Language modeling
OpenReview: https://openreview.net/forum?id=4fLr7H5D_eT

The two baselines of FjORD's Sec. 5, as one strategy with a `variant` switch.

`variant` "eFD" is extended Federated Dropout.
A client drops neurons and filters at random, keeping the fraction of every width its tier allows (`model_rates`, the tiers' p_max).
It trains that random submodel, drawn per round, layer and client as `FederatedDropout` draws it.
eFD cannot nest widths, so the server trains one independent model per tier, averaged over that tier's clients only.
The global model scored each round is the widest tier's model.

`variant` "FjORD+eFD" is FjORD, except that a client may also train widths up to the next tier's p_max.
A step whose width p is above the client's own p_max drops a random min(`dropout_cap`, 1 - p_max / p) of every width of the p-submodel.
The cap is 0.25, as in the paper.
Everything else is `FjORD`: nested widths, per-width batch-norm statistics and sample-weighted averaging.

Both average clients by train samples, as FjORD's WA does.
The paper describes these baselines in a few lines.
The per-round, per-layer redraw of eFD and the per-step dropout of FjORD + eFD are this port's reading of them.
"""

import random
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

from kairots.runtime.contracts import Job, Message, Result
from kairots.strategies.FjORD import FjORD
from kairots.strategies.Sliced import Sliced


class eFD(FjORD):
    GROUP = "Federated"
    # Every model that inherits `Sliceable` (models.base): its layer names say its widths.
    MODELS = ("Sliceable",)

    @dataclass(kw_only=True)
    class Config(FjORD.Config):
        name: str = "eFD"
        variant: Literal["eFD", "FjORD+eFD"] = "eFD"
        dropout_cap: float = 0.25

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.variant not in ("eFD", "FjORD+eFD"):
                raise ValueError("eFD variant is eFD or FjORD+eFD")
            if not 0 < self.dropout_cap < 1:
                raise ValueError("eFD dropout_cap lies in (0, 1)")
            if self.variant == "eFD" and self.distill:
                raise ValueError("eFD trains one width per client: no distillation")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.options: eFD.Config = config
        self.models: dict[float, dict[str, Tensor]] = {}

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """eFD keeps random positions, as Federated Dropout; FjORD + eFD keeps the first."""
        if self.options.variant == "eFD":
            # Federated Dropout's draw: fixed by round, client and field.
            draw = random.Random(f"{self.draw_seed}:{client_id}:{field}")
            return torch.tensor(sorted(draw.sample(range(width), keep)))
        return torch.arange(keep)

    def next_rate(self, *, rate: float) -> float:
        """The next tier's p_max, or `rate` for the widest tier."""
        wider = [width for width in self.config.model_rates if width > rate]
        return min(wider) if wider else rate

    def level_scalars(self, *, client_id: int) -> dict[str, float]:
        rate = self.rates[client_id]
        if self.options.variant == "eFD":
            return {"model_rate": rate}
        return {"model_rate": self.next_rate(rate=rate), "own_rate": rate}

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        if self.options.variant == "FjORD+eFD":
            # FjORD's downlink at the next tier's width (`level_scalars`).
            return super().build_downlink(
                global_params=global_params, client_id=client_id
            )
        if not self.models:
            self.models = {
                rate: {name: value.clone() for name, value in global_params.items()}
                for rate in self.config.model_rates
            }
        return Sliced.build_downlink(
            self, global_params=self.models[self.rates[client_id]], client_id=client_id
        )

    def client_update(self, *, worker: Any, job: Job) -> Result:
        if self.options.variant == "eFD":
            return Sliced.client_update(self, worker=worker, job=job)
        return super().client_update(worker=worker, job=job)

    def client_for(
        self, *, rate: float, scaled: tuple[str, ...], labels: tuple[int, ...], job: Job
    ) -> Any:
        if self.options.variant == "eFD":
            # Plain local training of the tier's random submodel.
            return Sliced.Client(rate=rate, scaled=scaled, labels=labels)
        trainer = super().client_for(rate=rate, scaled=scaled, labels=labels, job=job)
        full, _ = self.pending
        trainer.own = job.downlink.scalars["own_rate"]
        trainer.dropout_cap = self.options.dropout_cap
        trainer.full = full
        return trainer

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """FjORD + eFD: FjORD's aggregation; eFD: each tier's model over its own clients, the widest one global."""
        if self.options.variant == "FjORD+eFD":
            return super().aggregate(uplinks=uplinks, global_params=global_params)
        for rate, model in self.models.items():
            members = [
                message
                for message in uplinks
                if self.rates.get(int(message.sender.split(":")[1])) == rate
            ]
            if members:
                self.models[rate] = Sliced.aggregate(
                    self, uplinks=members, global_params=model
                )
        widest = max(self.config.model_rates)
        if widest not in self.models:
            return global_params
        return {name: value.clone() for name, value in self.models[widest].items()}
