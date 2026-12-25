"""Share only traffic patterns between cities and blend them into each city layer by layer.

Title: Personalized Federated Learning for Cross-City Traffic Prediction
Authors: Zhang et al.
Venue: International Joint Conference on Artificial Intelligence, 2024
DOI: 10.24963/ijcai.2024/611
Preprint: none
Code: https://github.com/ZYuSdu/pFedCTP/tree/e4cc5c4ffe12cc7d7b04c0c0922828b563bfaada
ID: 150283
Family: Personalized
Tasks: Forecasting

Each client is a city with its own sensors and roads (one client group per city), and `target_client` is the city with little data.
Every city starts from weights of its own and keeps all of them except the `shared` parameters, by default `STNet`'s traffic pattern.
At the start of a round a city moves each shared weight `w` towards the server's `g` by their similarity: `w + sim(g, w) * (g - w)`.
The similarity is the cosine, taken per column of a weight matrix and averaged, as in the authors' code.
The city then trains its whole model on `learner.batches_per_epoch` random batches, and the server averages the shared weights of all cities equally.

After the last round the target receives the shared weights once more, blends them the same way, and trains on its own data.
`evaluation.finetune_epochs` sets that training, and 0 leaves it out (pFedCTP-w/o FT).
KairoTS scores every city this way; the paper reports the target's `finetuned_*` row in `clients.jsonl`.
The authors' code fine-tunes the target's last local model without this final transfer; the paper's Algorithm 1 is followed here.

- `shared: []` sends the whole model (pFedCTP-All).
- `cities: "sources"` leaves the target out of the rounds (pFedCTP-T); it then copies the shared weights into a new model without blending.
  The paper trains the source cities on all their windows there: leave `learner.batches_per_epoch` unset.

The paper's setting is 4 cities, 90 rounds of 150 batches of 32 windows, Adam at 0.01 (0.001 in the code) and 50 fine-tuning epochs.
"""

from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor

from kairots.limits import Range, check
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.Traditional import Traditional

NEWCOMER = "pfedctp.newcomer"


class pFedCTP(Traditional):
    GROUP = "Personalized"
    TASKS = ("Forecasting",)
    SERVER_SCORED = False

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "pFedCTP"
        # The client with little data; clients are numbered in group order.
        target_client: Annotated[int, Range(low=0)] = 0
        # Prefixes of the parameters sent; empty sends the whole model.
        shared: tuple[str, ...] = ("pattern.",)
        cities: Literal["all", "sources"] = "all"

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: pFedCTP.Config = config
        self.completed = 0

    def is_shared(self, *, key: str) -> bool:
        return not self.config.shared or key.startswith(tuple(self.config.shared))

    def initial_client_state(
        self, *, global_params: dict[str, Tensor], client_id: int, experiment: Any
    ) -> ClientState:
        """Weights of the client's own, drawn from its own seed."""
        if not any(self.is_shared(key=key) for key in global_params):
            raise ValueError(
                f"strategy.shared {list(self.config.shared)} matches no parameter of "
                f"{experiment.model.name}"
            )
        with torch.random.fork_rng(devices=[]):
            # Seed 0 is the server's own draw.
            torch.manual_seed(experiment.runtime.seed + client_id + 1)
            model = get(category="models", name=experiment.model.name)(
                config=experiment.model
            )
        newcomer = (
            self.config.cities == "sources" and client_id == self.config.target_client
        )
        return ClientState(
            model_state={
                key: value.detach().clone() for key, value in model.state_dict().items()
            },
            extra={NEWCOMER: True} if newcomer else {},
        )

    def client_parameters(
        self, *, global_params: dict[str, Tensor], state: ClientState
    ) -> dict[str, Tensor]:
        """The client's model with the server's shared weights blended in."""
        merge = replaced if NEWCOMER in state.extra else blended
        return {
            key: merge(own=value, received=global_params[key])
            if self.is_shared(key=key)
            else value
            for key, value in state.model_state.items()
        }

    def client_update(self, *, worker: Any, job: Job) -> Result:
        start = self.client_parameters(
            global_params=job.downlink.tensors, state=job.state
        )
        return super().client_update(
            worker=worker,
            job=replace(job, state=replace(job.state, model_state=start)),
        )

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """The next round blends into the client's own trained weights, so all are kept."""
        return self.sent(parameters=parameters), parameters

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """Cities weigh the same, so no count is sent."""
        return {}

    def sent(self, *, parameters: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            key: value for key, value in parameters.items() if self.is_shared(key=key)
        }

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        if self.config.target_client not in client_ids:
            raise ValueError(
                f"strategy.target_client {self.config.target_client} is not one of the training "
                f"clients {client_ids}"
            )
        if self.config.cities == "sources":
            client_ids = [
                client_id
                for client_id in client_ids
                if client_id != self.config.target_client
            ]
            if not client_ids:
                raise ValueError("cities 'sources' needs a client besides target")
        return super().select_clients(
            client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors=self.sent(parameters=global_params),
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        self.completed += 1
        return {
            **global_params,
            **{
                key: torch.stack([message.tensors[key] for message in uplinks]).mean(0)
                for key in uplinks[0].tensors
            },
        }

    def broadcast(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> list[Message]:
        """The final transfer to the target city."""
        if self.completed < self.config.iterations:
            return []
        return [
            self.build_downlink(
                global_params=global_params, client_id=self.config.target_client
            )
        ]


def blended(*, own: Tensor, received: Tensor) -> Tensor:
    """Move `own` towards `received` by their mean cosine similarity over columns."""
    similarity = torch.cosine_similarity(own, received, dim=0).mean()
    return own + similarity * (received - own)


def replaced(*, own: Tensor, received: Tensor) -> Tensor:
    return received
