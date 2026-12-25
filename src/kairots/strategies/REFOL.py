"""Learn online, only on clients whose data drifted, and weight their models by the road graph.

Title: REFOL: Resource-Efficient Federated Online Learning for Traffic Flow Forecasting
Authors: Liu et al.
Venue: IEEE Transactions on Intelligent Transportation Systems, 2025
DOI: none
Preprint: arXiv:2411.14046v1
Code: https://github.com/yuppielqx/REFOL/tree/fb76999a3bcee11d2a3a0d35b4a13958732f7774
ID: 4074
Family: Traditional
Tasks: Forecasting

Each round brings one new window to every client, through `training: Stream`.
A client divides the input window by its sum and compares it with the one it last trained on, by Kullback-Leibler divergence.
Below `threshold` it forecasts with its saved local model, does not train, and sends nothing.
Otherwise it downloads the global model, forecasts with it, takes `learner.epochs` gradient steps on the window, saves the result and uploads it.
Every client participates in its first round.

The server puts the participants on the directed road graph and adds one virtual node that holds the previous global model.
All participants and the virtual node itself point to the virtual node.
Call that adjacency `A` and its in-degrees `D`.
The weights are the virtual node's column of `(D^-1/2 A D^-1/2)^graph_layers`, divided by their sum.
As in DCRNN, two sensors are adjacent when `exp(-cost^2 / std^2)` of their listed road distance is at least `graph_threshold`.
Every sensor is adjacent to itself.

The other methods of the paper are settings of this one.
REFOL-D is `aggregation: "none"`, and REFOL-V2 is `aggregation: "average"`.
REFOL-V1 is `participation: "random"` with `join_ratio`, and FOL-vanilla is the same with `aggregation: "average"`.

`reference: "code"` divides the weights reaching each node by their sum in every graph layer instead of once at the end.
It also participates only above `threshold`, not at it.
The code reports a participant's error during its training passes, after it has seen the target; here it is always the forecast made before training.
For more than one output step the code's GRU also reads the true future values; use any forecasting model here.
A round without participants leaves the global model unchanged.
The paper's setting is `GRU` with one layer of 128 units, plain SGD at 0.001 and 5 epochs.
"""

from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor

from kairots.limits import OneOf, Range, check
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.Traditional import Traditional

DETECT = "refol.detect"
WINDOW = "refol.window"
REFERENCES = ("paper", "code")


class REFOL(Traditional):
    GROUP = "Federated"
    TASKS = ("Forecasting",)
    REQUIRES = {
        "training.name": ("Stream",),
        "training.first": (1,),
        "training.step": (1,),
        "training.history": (1,),
        "learner.name": ("Gradient",),
        "groups": ((),),
        "client_model": (None,),
    }

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "REFOL"
        reference: Annotated[str, OneOf(REFERENCES)] = "paper"
        # Who trains: clients whose window drifted, or `join_ratio` of all at random.
        participation: Literal["drift", "random"] = "drift"
        # Divergence at which a client participates; the paper studies 0 to 0.0006.
        threshold: Annotated[float, Range(low=0.0)] = 0.0003
        aggregation: Literal["graph", "average", "none"] = "graph"
        graph_layers: Annotated[int, Range(low=1)] = 2
        graph_threshold: Annotated[float, Range(low=0.0, high=1.0)] = 0.1

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: REFOL.Config = config
        # `[clients, clients]`, 1 where the row's sensor points to the column's.
        self.adjacency: Tensor | None = None
        self.drifted: list[int] = []

    @staticmethod
    def validate(*, experiment: Any) -> None:
        if experiment.strategy.aggregation != "graph":
            return
        name = experiment.data.source.name
        if not hasattr(get(category="data/sources", name=name), "graph"):
            raise ValueError(
                f"REFOL weighs clients by a road graph, and {name} has none; set "
                "strategy.aggregation to 'average' or use a source with a graph"
            )
        if not hasattr(experiment.data.partition, "nodes"):
            raise ValueError("REFOL's road graph needs one client per node (PerNode)")

    def setup(self, *, experiment: Any) -> None:
        if self.config.aggregation != "graph":
            return
        config = experiment.data.source
        source = get(category="data/sources", name=config.name)
        count = source.node_count(config=config)
        adjacency = road_adjacency(
            edges=source.graph(config=config),
            count=count,
            threshold=self.config.graph_threshold,
        )
        nodes = sorted(experiment.data.partition.nodes) or list(range(count))
        self.adjacency = adjacency[nodes][:, nodes]

    # Client side.

    def initial_state(self, *, global_params: dict[str, Tensor]) -> ClientState:
        """Every client starts with a copy of the first global model."""
        return ClientState(
            model_state={key: value.clone() for key, value in global_params.items()}
        )

    def client_update(self, *, worker: Any, job: Job) -> Result:
        if job.operation == DETECT:
            return self.detect(worker=worker, job=job)
        window = self.input_window(worker=worker, job=job)
        if self.config.aggregation != "none":
            # The downloaded global model replaces the saved local one.
            job = replace(job, state=replace(job.state, model_state={}))
        result = super().client_update(worker=worker, job=job)
        result.state.extra[WINDOW] = window
        return result

    def detect(self, *, worker: Any, job: Job) -> Result:
        """Report a drift, or forecast the new window with the saved local model."""
        drifted = self.config.participation == "drift" and self.has_drifted(
            window=self.input_window(worker=worker, job=job),
            previous=job.state.extra.get(WINDOW),
        )
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                scalars={"drifted": 1.0} if drifted else {},
            ),
            state=job.state,
            # With random participation the server has not picked yet; a picked
            # client's own forecast replaces this one.
            metrics={}
            if drifted
            else worker.stream_errors(
                client_id=job.client_id,
                parameters=job.state.model_state,
                windows=worker.due_windows(
                    client_id=job.client_id, current_iteration=job.operation_id[0]
                ),
            ),
            train_samples=0,
        )

    def input_window(self, *, worker: Any, job: Job) -> Tensor:
        """The round's input window in the data's own units, every channel in one vector."""
        [(start, _)] = worker.due_windows(
            client_id=job.client_id, current_iteration=job.operation_id[0]
        )
        record = worker.records[job.client_id]
        length = worker.client_experiment(client_id=job.client_id).lengths()[0]
        values = torch.as_tensor(
            worker.client_data(client_id=job.client_id).values[start : start + length]
        )[:, : len(record.mean)].double()
        mean = torch.tensor(record.mean, dtype=torch.float64)
        scale = torch.tensor(record.scale, dtype=torch.float64)
        return (values * scale + mean).flatten()

    def has_drifted(self, *, window: Tensor, previous: Tensor | None) -> bool:
        if previous is None:
            return True
        divergence = kl_divergence(window=window, previous=previous)
        if self.config.reference == "code":
            return divergence > self.config.threshold
        return divergence >= self.config.threshold

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """The trained model is saved locally and, with a server, also uploaded."""
        return ({} if self.config.aggregation == "none" else parameters), parameters

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """The weights come from the graph, so no count is sent."""
        return {}

    # Server side.

    def prepare_round(self, *, query: Any) -> None:
        self.drifted = [
            answer.operation_id[1]
            for answer in query(operation=DETECT, tensors={})
            if answer.uplink.scalars
        ]

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        if self.config.participation == "drift":
            return self.drifted
        return super().select_clients(
            client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return super().build_downlink(
            global_params={} if self.config.aggregation == "none" else global_params,
            client_id=client_id,
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not uplinks or self.config.aggregation == "none":
            return global_params
        weights = torch.full((len(uplinks),), 1 / len(uplinks), dtype=torch.float64)
        models = [message.tensors for message in uplinks]
        if self.config.aggregation == "graph":
            weights = self.graph_weights(
                members=[int(message.sender.split(":")[1]) for message in uplinks]
            )
            models.append(global_params)
        return {
            key: torch.tensordot(
                weights.to(value.dtype),
                torch.stack([model[key] for model in models]),
                1,
            )
            for key, value in global_params.items()
        }

    def graph_weights(self, *, members: list[int]) -> Tensor:
        """Weights of the members' models, then of the previous global model."""
        assert self.adjacency is not None
        count = len(members)
        adjacency = torch.zeros(count + 1, count + 1, dtype=torch.float64)
        adjacency[:count, :count] = self.adjacency[members][:, members]
        adjacency[:, count] = 1
        scale = adjacency.sum(0).rsqrt()
        layer = scale[:, None] * adjacency * scale
        if self.config.reference == "code":
            layer = layer / layer.sum(0)
        weights = torch.linalg.matrix_power(layer, self.config.graph_layers)[:, count]
        return weights / weights.sum()


def kl_divergence(*, window: Tensor, previous: Tensor) -> float:
    """`KL(window || previous)` of the two windows, each divided by its sum."""
    window, previous = window / window.sum(), previous / previous.sum()
    terms = torch.where(window > 0, window * (window / previous).log(), 0.0)
    # Rounding can put equal windows just below zero.
    return max(0.0, float(terms.sum()))


def road_adjacency(*, edges: list[list[float]], count: int, threshold: float) -> Tensor:
    """DCRNN's thresholded Gaussian kernel of the road distances, as 0 and 1."""
    distance = torch.full((count, count), torch.inf, dtype=torch.float64)
    for start, end, cost in edges:
        distance[int(start), int(end)] = cost
    distance.fill_diagonal_(0.0)
    deviation = distance[distance.isfinite()].std(correction=0)
    return ((-((distance / deviation) ** 2)).exp() >= threshold).double()
