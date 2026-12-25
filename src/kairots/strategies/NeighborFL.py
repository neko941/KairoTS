"""Let every client pick, test and drop the neighbors it averages its model with.

Title: Individualized Federated Learning for Traffic Prediction with Error Driven Aggregation
Authors: Chen et al.
Venue: ACM Journal on Autonomous Transportation Systems, 2026
DOI: 10.1145/3796508
Preprint: arXiv:2407.12226v2
Code: https://github.com/hanglearning/NeighborFL/tree/657ac60cbec9af1185f7468cd11dc7688dedccaf
ID: 89358
Family: Decentralized
Tasks: Forecasting

There is no server: each client owns a model `A` and a set of favorite neighbors, empty at the start.
Its candidates are the clients within `radius` miles, from near to far.
Each round brings new windows through `training: Stream`, and every client does the following.

1. It forecasts them with `A` and, when it is testing a candidate, also with `A_eval`, the average that includes the candidate's model.
2. If `A_eval` has the smaller error, the candidate becomes a favorite and training starts from `A_eval`; otherwise it starts from `A`.
3. It trains, then sets `A` to the plain mean of its own and its favorites' newly trained models.
4. If the error of `A` rose for `rising_rounds` rounds in a row, it removes a favorite.
5. It picks the nearest candidate that is not a favorite and not waiting, and builds the next `A_eval`.

A rejected or removed neighbor waits one round longer after each time.
Its reputation is the sum of `error(A) - error(A_eval)` over its tests.
The reported `stream_*` errors are those of `A`.

`neighbors` also selects the paper's baselines: `"none"` is Centralized, `"all"` is NaiveFL and `"radius"` is r-NaiveFL.
The paper's R1, R3, L1 and L3 are `removal` `"reputation"` or `"last"` with `rising_rounds` 1 or 3.
Algorithm 9 prints one comparison fewer than its text and the code; the text is followed.

`reference: "code"` rounds the errors to two decimals before comparing them.
It removes no favorite in a round that added one, and a successful test shortens the neighbor's waiting time by one.
A favorite removed by reputation or at random still counts in that round's `A_eval`.
`removal: "random"`, `trigger: "chance"`, and more than one removal or candidate per round come from the code only.

`bucket_miles` replaces exact distances with the smallest listed radius that contains the neighbor, as in Algorithm 1a.
The paper computes that test inside a garbled circuit; here the same test runs in plain numbers, and its messages are not billed.

`pretrain_windows` trains every client's first model on that many of its first windows, for `learner.epochs`.
Set `training.skip` so that the stream starts after them.
The paper's setting is an `LSTM` with two layers of 128 units, `layer_dropout: false` and dropout 0.2, trained with `RMSprop` for 5 epochs with batch size 1.
With 12 input steps its stream is `first: 12`, `step: 12` and `history: 60`.
"""

import math
import random
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor

from kairots.limits import OneOf, Range, check
from kairots.registry import get
from kairots.runtime.contracts import Job, Message, Result
from kairots.runtime.seeds import derive_seed
from kairots.strategies.Decentralized import Decentralized

ERRORS = "neighborfl.errors"
TRIAL = "neighborfl.trial"
REFERENCES = ("paper", "code")
EARTH_MILES = 6371.0088 * 0.621371192
DEGREE_MILES = 69.093


class NeighborFL(Decentralized):
    GROUP = "Decentralized"
    TASKS = ("Forecasting",)
    REQUIRES = {
        "training.name": ("Stream",),
        "learner.name": ("Gradient",),
        "strategy.topology": ("FullyConnected",),
        "groups": ((),),
        "client_model": (None,),
    }

    @dataclass(kw_only=True)
    class Config(Decentralized.Config):
        name: str = "NeighborFL"
        reference: Annotated[str, OneOf(REFERENCES)] = "paper"
        # Whose models a client averages with; all but `favorite` are fixed.
        neighbors: Literal["favorite", "radius", "all", "none"] = "favorite"
        # Miles within which clients are candidates; 0 takes every client.
        radius: Annotated[float, Range(low=0.0)] = 1.0
        # Growing radii that end at `radius`; empty uses exact distances.
        bucket_miles: tuple[float, ...] = ()
        # Error compared between the two models.
        error: Literal["mse", "mae", "rmse"] = "mse"
        candidates: Annotated[int, Range(low=1)] = 1
        trigger: Literal["rising", "chance", "never"] = "rising"
        rising_rounds: Annotated[int, Range(low=1)] = 1
        removal_chance: Annotated[float, Range(low=0.0, high=1.0)] = 0.2
        removal: Literal["last", "reputation", "random"] = "last"
        removals: Annotated[int, Range(low=1)] = 1
        # First train windows each client's initial model is fitted on.
        pretrain_windows: Annotated[int, Range(low=0)] = 0

        def __post_init__(self) -> None:
            check(self)
            radii = list(self.bucket_miles)
            if radii and (
                radii != sorted(set(radii)) or radii[0] <= 0 or radii[-1] != self.radius
            ):
                raise ValueError(
                    "NeighborFL bucket_miles must grow and end at strategy.radius"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: NeighborFL.Config = config
        self.seed = 0
        # Longitude and latitude per client.
        self.places: list[tuple[float, float]] = []
        # Per client: candidates from near to far, favorites in the order they joined,
        # neighbors under test, and its error in every round.
        self.nearby: dict[int, list[int]] = {}
        self.favorites: dict[int, list[int]] = {}
        self.testing: dict[int, list[int]] = {}
        self.errors: dict[int, list[float]] = {}
        # Per client and neighbor.
        self.last_try: dict[int, dict[int, int]] = {}
        self.waiting: dict[int, dict[int, int]] = {}
        self.reputation: dict[int, dict[int, float]] = {}

    @staticmethod
    def validate(*, experiment: Any) -> None:
        name = experiment.data.source.name
        if experiment.strategy.neighbors in ("favorite", "radius") and not hasattr(
            get(category="data/sources", name=name), "locations"
        ):
            raise ValueError(
                f"NeighborFL finds neighbors by location, and {name} has none; set "
                "strategy.neighbors to 'all' or 'none' or use a source with locations"
            )
        if experiment.strategy.pretrain_windows > experiment.training.skip:
            raise ValueError(
                "NeighborFL would pretrain on streamed windows; raise training.skip to "
                "at least strategy.pretrain_windows"
            )

    def setup(self, *, experiment: Any) -> None:
        self.seed = experiment.runtime.seed
        if self.config.neighbors in ("favorite", "radius"):
            source = experiment.data.source
            places = get(category="data/sources", name=source.name).locations(
                config=source
            )
            self.places = list(places.values())

    # Client side.

    def client_update(self, *, worker: Any, job: Job) -> Result:
        current_iteration, client_id, _ = job.operation_id
        if current_iteration == 0 and self.config.pretrain_windows:
            windows = worker.client_data(client_id=client_id).splits["train"]
            fitted = worker.update(
                job=job,
                client=self.Client(),
                windows=windows[: self.config.pretrain_windows],
            )
            job = replace(
                job, state=replace(job.state, model_state=fitted.state.model_state)
            )
        due = worker.due_windows(
            client_id=client_id, current_iteration=current_iteration
        )
        scores = worker.stream_errors(
            client_id=client_id, parameters=job.state.model_state, windows=due
        )
        errors = [self.score(scores=scores)]
        trial = job.state.extra.get(TRIAL)
        if trial is not None:
            tested = worker.stream_errors(
                client_id=client_id, parameters=trial, windows=due
            )
            errors.append(self.score(scores=tested))
            if errors[1] < errors[0]:
                job = replace(job, state=replace(job.state, model_state=trial))
        result = super().client_update(worker=worker, job=job)
        result.metrics.update(scores)
        result.state = replace(result.state, extra={ERRORS: errors})
        return result

    def score(self, *, scores: dict[str, float]) -> float:
        value = (
            math.sqrt(scores["stream_mse"])
            if self.config.error == "rmse"
            else scores[f"stream_{self.config.error}"]
        )
        # official code: errors are compared after rounding.
        return float(f"{value:.2f}") if self.config.reference == "code" else value

    # Between clients.

    def exchange(self, *, results: list[Any]) -> list[Message]:
        trained = {
            result.operation_id[1]: result.state.model_state for result in results
        }
        if self.places and max(trained) >= len(self.places):
            raise ValueError("NeighborFL needs one location per client")
        messages: list[Message] = []
        for result in results:
            current_iteration, client_id, _ = result.operation_id
            if client_id not in self.nearby:
                self.meet(client_id=client_id, client_ids=sorted(trained))
            joined = self.judge(
                client_id=client_id,
                current_round=current_iteration + 1,
                errors=result.state.extra[ERRORS],
            )
            favorites = self.favorites[client_id]
            received = list(favorites)
            own = average(models=[trained[peer] for peer in (client_id, *received)])
            removed = self.remove(
                client_id=client_id,
                current_round=current_iteration + 1,
                joined=joined,
            )
            testing = self.pick(
                client_id=client_id, current_round=current_iteration + 1
            )
            extra: dict[str, Any] = {}
            if testing:
                members = [client_id, *favorites, *testing]
                # official code: only the last added one leaves this average at once.
                if self.config.reference == "code" and self.config.removal != "last":
                    members += removed
                extra[TRIAL] = average(models=[trained[peer] for peer in members])
            result.state = replace(result.state, model_state=own, extra=extra)
            messages.extend(
                Message(
                    sender=f"client:{peer}",
                    receiver=f"client:{client_id}",
                    tensors=trained[peer],
                )
                for peer in (*received, *testing)
            )
        return messages

    def meet(self, *, client_id: int, client_ids: list[int]) -> None:
        """Algorithm 1: find the candidates and start with no favorite, or with a fixed set."""
        others = [peer for peer in client_ids if peer != client_id]
        if self.config.neighbors in ("favorite", "radius"):
            distance = {
                peer: self.distance(client_id=client_id, peer=peer) for peer in others
            }
            others = sorted(
                (peer for peer in others if distance[peer] < math.inf),
                key=lambda peer: distance[peer],
            )
        self.nearby[client_id] = others
        fixed = self.config.neighbors in ("radius", "all")
        self.favorites[client_id] = list(others) if fixed else []
        self.testing[client_id] = []
        self.errors[client_id] = []
        self.last_try[client_id] = {}
        self.waiting[client_id] = {}
        self.reputation[client_id] = {}

    def distance(self, *, client_id: int, peer: int) -> float:
        """Miles, or the bucket's position, to a client; infinite outside the radius."""
        here, there = self.places[client_id], self.places[peer]
        limit = self.config.radius or math.inf
        if not self.config.bucket_miles:
            miles = haversine_miles(here=here, there=there)
            return miles if miles <= limit else math.inf
        east = (there[0] - here[0]) * math.cos(math.radians(here[1]))
        squared = east**2 + (there[1] - here[1]) ** 2
        for index, miles in enumerate(self.config.bucket_miles):
            if squared <= (miles / DEGREE_MILES) ** 2:
                return float(index)
        return math.inf

    def judge(self, *, client_id: int, current_round: int, errors: list[float]) -> bool:
        """Algorithm 6: settle the tested candidates; True when they became favorites."""
        self.errors[client_id].append(errors[0])
        waiting, reputation = self.waiting[client_id], self.reputation[client_id]
        joined = len(errors) == 2 and errors[1] < errors[0]
        for peer in self.testing[client_id]:
            reputation[peer] = reputation.get(peer, 0.0) + errors[0] - errors[1]
            if joined:
                self.favorites[client_id].append(peer)
                if self.config.reference == "code":
                    waiting[peer] = max(0, waiting.get(peer, 0) - 1)
            else:
                self.postpone(client_id=client_id, peer=peer, at=current_round)
        return joined

    def postpone(self, *, client_id: int, peer: int, at: int) -> None:
        self.last_try[client_id][peer] = at
        self.waiting[client_id][peer] = self.waiting[client_id].get(peer, 0) + 1

    def remove(self, *, client_id: int, current_round: int, joined: bool) -> list[int]:
        """Algorithm 9: drop favorites when the trigger fires, and return them."""
        config, favorites = self.config, self.favorites[client_id]
        if config.neighbors != "favorite" or config.trigger == "never":
            return []
        draw = random.Random(
            derive_seed(
                seed=self.seed,
                current_iteration=current_round,
                client_id=client_id,
                operation="neighborfl-remove",
            )
        )
        if config.trigger == "chance":
            fires = draw.random() <= config.removal_chance
        else:
            last = self.errors[client_id][-config.rising_rounds - 1 :]
            fires = (
                len(last) > config.rising_rounds
                and all(before < after for before, after in zip(last, last[1:]))
                # official code: not in a round that added a favorite.
                and not (joined and config.reference == "code")
            )
        if not fires:
            return []
        if config.removal == "last":
            removed = favorites[::-1][: config.removals]
        elif config.removal == "random":
            removed = draw.sample(favorites, min(config.removals, len(favorites)))
        else:
            reputation = self.reputation[client_id]
            ranked = sorted(reputation, key=lambda peer: reputation[peer])
            removed = [peer for peer in ranked if peer in favorites][: config.removals]
        for peer in removed:
            favorites.remove(peer)
            self.postpone(client_id=client_id, peer=peer, at=current_round)
        return removed

    def pick(self, *, client_id: int, current_round: int) -> list[int]:
        """Algorithm 2: the nearest candidates whose waiting time is over."""
        if self.config.neighbors != "favorite":
            return []
        last_try, waiting = self.last_try[client_id], self.waiting[client_id]
        testing = [
            peer
            for peer in self.nearby[client_id]
            if peer not in self.favorites[client_id]
            and last_try.get(peer, 0) + waiting.get(peer, 0) < current_round
        ][: self.config.candidates]
        self.testing[client_id] = testing
        return testing


def average(*, models: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    return {
        key: torch.stack([model[key] for model in models]).mean(0)
        if value.is_floating_point()
        else value
        for key, value in models[0].items()
    }


def haversine_miles(*, here: tuple[float, float], there: tuple[float, float]) -> float:
    """Great-circle distance between two `(longitude, latitude)` points in degrees."""
    east, north, other_east, other_north = map(math.radians, (*here, *there))
    chord = (
        math.sin((other_north - north) / 2) ** 2
        + math.cos(north)
        * math.cos(other_north)
        * math.sin((other_east - east) / 2) ** 2
    )
    return 2 * EARTH_MILES * math.asin(math.sqrt(chord))
