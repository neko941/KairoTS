"""Federated forecasting with cross-domain aligned discrete prototypical memories.

Title: Discrete Prototypical Memories for Federated Time Series Foundation Models
Authors: Deng et al.
Venue: preprint
DOI: none
Preprint: arXiv:2604.04475v1
Code: https://github.com/LiweiDengDavid/FeDPM/tree/9397431d4f8b894605ef70a88dde5323602da575
ID: 2431
Family: Personalized, Heterogeneous
Tasks: Forecasting

Only the prototypical memory and, for cosine aggregation, its usage counts cross the network.
Every domain trains its local encoder, decoder and memory each round (paper Algorithm 1).
The objective is `FeDPM.local_loss`, so the client overrides `fit`.
Usage counts are reset at the start of a round and accumulated over all local epochs (paper Algorithm 1 and Appendix; official Client.py:185, 211).

`cos_similarity` aggregation (paper Sec. 3.3):

- Prototypes of different domains whose cosine similarity exceeds `similarity_threshold` are joined by edges.
  Breadth-first search gives the connected components.
- Components with at least two prototypes are clusters; the centroids of the `min(clusters, floor(gamma * memory_size))` largest form the shared memory.
- `memory_fill="client_personalized"` (paper) fills each domain's remaining slots with its unclustered prototypes of highest score.
- `reference="paper"` scores a prototype by normalized usage minus its largest cosine to the other domains' unclustered prototypes (paper Eq. 4).
- `reference="code"` scores it by normalized usage minus its mean cosine to every prototype of the other domains (official Server.py:192-234).
- `memory_fill="random_isolated"` fills the shared remainder with randomly drawn unclustered prototypes.
  `"none"` leaves it zero (official ablation options, paper Table 4).

`fedavg` replaces this with a sample-weighted mean of the memories (paper Table 4, official Server.py:40-55).
`disable_memory_aggregation` skips aggregation (paper Table 4, Local Memory); every domain starts from the server's single initial memory.

`reference` selects the paper or the official code wherever they differ on the server:

- `"paper"`: domain n trains the next round from its own P_G,n (paper Sec. 3 and Algorithm 1, ClientUpdate(n, P_G,n)).
  A Local Memory domain keeps its trained memory across rounds and uploads nothing ("kept entirely local", paper Sec. 4.3).
- `"code"`: every domain trains the next round from the first domain's personalized memory.
  The official server stores that memory as its global model (official Server.py:333-335, federated_trainer.py:97-100).
  Each domain is still scored with its own memory (federated_trainer.py:157-164).
  A Local Memory domain reloads the initial memory at the start of every round (official Client.py:159).
  It is scored with the memory it has just trained.

`dp_noise` adds Gaussian, Laplace or exponential noise to each uploaded memory before aggregation (paper Table 6, official privacy.py).
`dp_noise_scale` is the Gaussian standard deviation and the exponential mean.
For Laplace it is the scale under `reference="paper"` (paper Sec. 4.3) and the inverse scale under `reference="code"` (official privacy.py:23-27).
The two agree at the published value 1.
There is no global model to score: every domain is evaluated with its own state and personalized memory.
"""

from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import functional

from kairots.models.FeDPM import SHARED, USAGE
from kairots.registry import get
from kairots.runtime.contracts import ClientState, Message
from kairots.strategies.Traditional import Traditional


class FeDPM(Traditional):
    GROUP = "Personalized"
    MODELS = ("FeDPM",)
    SERVER_SCORED = False

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FeDPM"
        join_ratio: float = 1.0
        reset_optimizer_each_round: bool = True
        aggregation: Literal["cos_similarity", "fedavg"] = "cos_similarity"
        similarity_threshold: float = 0.7
        gamma: float = 0.95
        memory_fill: Literal["client_personalized", "random_isolated", "none"] = (
            "client_personalized"
        )
        reference: Literal["paper", "code"] = "paper"
        disable_memory_aggregation: bool = False
        dp_noise: Literal["none", "gaussian", "laplace", "exponential"] = "none"
        dp_noise_scale: float = 1.0

        def __post_init__(self) -> None:
            if self.join_ratio != 1.0:
                raise ValueError(
                    "FeDPM trains every domain each round: join_ratio must be 1"
                )
            if self.aggregation not in ("cos_similarity", "fedavg"):
                raise ValueError(
                    "FeDPM aggregation must be 'cos_similarity' or 'fedavg'"
                )
            if self.memory_fill not in (
                "client_personalized",
                "random_isolated",
                "none",
            ):
                raise ValueError("FeDPM memory_fill is unknown")
            if self.reference not in ("paper", "code"):
                raise ValueError("FeDPM reference must be 'paper' or 'code'")
            if not -1.0 <= self.similarity_threshold <= 1.0:
                raise ValueError("FeDPM similarity_threshold lies in [-1, 1]")
            if not 0.0 <= self.gamma <= 1.0:
                raise ValueError("FeDPM gamma lies in [0, 1]")
            if self.dp_noise not in ("none", "gaussian", "laplace", "exponential"):
                raise ValueError("FeDPM dp_noise is unknown")
            if self.dp_noise != "none" and self.dp_noise_scale <= 0.0:
                raise ValueError("FeDPM dp_noise_scale must be positive")

    def __init__(self, *, config: Config) -> None:
        self.config = config
        self.personalized: dict[int, Tensor] = {}

    @dataclass(kw_only=True)
    class Client(Traditional.Client):
        def fit(
            self,
            *,
            learner: Any,
            model: Any,
            optimizer: Any,
            batches: Any,
            epochs: int,
            device: Any,
            loss_function: Any,
            reference_parameters: dict[str, Tensor],
        ) -> float:
            model.reset_usage()
            losses: list[float] = []
            for _ in range(epochs):
                model.train()
                for batch in batches:
                    batch_x = batch[0].to(device)
                    batch_y = batch[1].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = model.local_loss(batch_x=batch_x, batch_y=batch_y)
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
            return sum(losses) / max(len(losses), 1)

    def initial_client_state(
        self, *, global_params: dict[str, Tensor], client_id: int, experiment: Any
    ) -> ClientState:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(experiment.runtime.seed + client_id)
            model = get(category="models", name=experiment.model.name)(
                config=experiment.model
            )
        state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
            if key != SHARED
        }
        if self._kept_local():
            # Every domain starts from the server's single initial memory (official federated_trainer.py:96-100).
            state[SHARED] = global_params[SHARED].detach().clone()
        return ClientState(model_state=state, extra={"client_id": client_id})

    def _kept_local(self) -> bool:
        return (
            self.config.disable_memory_aggregation and self.config.reference == "paper"
        )

    def _memory(self, *, global_params: dict[str, Tensor], client_id: int) -> Tensor:
        memory = self.personalized.get(client_id, global_params.get(SHARED))
        if memory is None:
            raise RuntimeError(f"FeDPM has no memory for client {client_id}")
        return memory

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        receiver = f"client:{client_id}"
        if self._kept_local():
            return Message(sender="server", receiver=receiver, tensors={})
        if self.config.disable_memory_aggregation:
            # The official client reloads the never-aggregated initial memory every round (Client.py:159).
            memory = global_params[SHARED]
        elif self.config.reference == "code" and self.personalized:
            memory = self.personalized[min(self.personalized)]
        else:
            memory = self._memory(global_params=global_params, client_id=client_id)
        return Message(sender="server", receiver=receiver, tensors={SHARED: memory})

    def client_parameters(
        self, *, global_params: dict[str, Tensor], state: ClientState
    ) -> dict[str, Tensor]:
        if self._kept_local():
            return dict(state.model_state)
        memory = self._memory(
            global_params=global_params, client_id=state.extra["client_id"]
        )
        return {**state.model_state, SHARED: memory}

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        if self._kept_local():
            return {}, dict(parameters)
        if self.config.disable_memory_aggregation:
            kept = {key: value for key, value in parameters.items() if key != SHARED}
            return {SHARED: parameters[SHARED]}, kept
        kept = {key: value for key, value in parameters.items() if key != SHARED}
        uplink = {SHARED: parameters[SHARED]}
        if self.config.aggregation == "cos_similarity":
            uplink[USAGE] = parameters[USAGE]
        return uplink, kept

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        if self.config.aggregation == "fedavg" and SHARED in tensors:
            return {"train_samples": float(train_samples)}
        return {}

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if self._kept_local():
            self.personalized = {}
            return global_params
        if self.config.disable_memory_aggregation:
            # Official Local Memory scores each domain with the memory it has just trained (federated_trainer.py:148-155).
            self.personalized = {
                int(message.sender.split(":")[1]): message.tensors[SHARED]
                .detach()
                .clone()
                for message in uplinks
            }
            return global_params
        if not uplinks or any(SHARED not in message.tensors for message in uplinks):
            raise ValueError("FeDPM aggregation needs a memory from every domain")
        clients = [int(message.sender.split(":")[1]) for message in uplinks]
        memories = [self._noisy(memory=message.tensors[SHARED]) for message in uplinks]
        if len({tuple(memory.shape) for memory in memories}) != 1:
            raise ValueError("FeDPM client memories differ in shape")
        self.personalized = {}
        if self.config.aggregation == "fedavg":
            return {SHARED: self._weighted(memories=memories, messages=uplinks)}
        usages = [
            message.tensors[USAGE].detach().to(memories[0]) for message in uplinks
        ]
        shared, personalized = self._align(memories=memories, usages=usages)
        if personalized is not None:
            self.personalized = dict(zip(clients, personalized, strict=True))
        return {SHARED: shared}

    def _noisy(self, *, memory: Tensor) -> Tensor:
        """Normal(0, scale), Exponential(rate=1/scale) and Laplace(0, scale), or Laplace(0, 1/scale) as in official privacy.py:23-27."""
        memory = memory.detach().clone()
        scale = self.config.dp_noise_scale
        kind = self.config.dp_noise
        if kind == "none":
            return memory
        if kind == "gaussian":
            noise = torch.randn_like(memory) * scale
        elif kind == "laplace":
            spread = scale if self.config.reference == "paper" else 1.0 / scale
            noise = torch.distributions.Laplace(
                torch.zeros_like(memory), torch.full_like(memory, spread)
            ).sample()
        else:
            noise = torch.distributions.Exponential(
                torch.full_like(memory, 1.0 / scale)
            ).sample()
        return memory + noise

    def _weighted(self, *, memories: list[Tensor], messages: list[Message]) -> Tensor:
        counts = [message.scalars["train_samples"] for message in messages]
        if any(count <= 0 for count in counts):
            raise ValueError("FeDPM fedavg requires positive sample counts")
        total = sum(counts)
        return torch.stack(
            [
                memory * (count / total)
                for memory, count in zip(memories, counts, strict=True)
            ]
        ).sum(dim=0)

    def _align(
        self, *, memories: list[Tensor], usages: list[Tensor]
    ) -> tuple[Tensor, list[Tensor] | None]:
        """Return the shared memory and, for `client_personalized`, one memory per uplink (official Server.py:57-265)."""
        stacked = torch.stack(memories)
        count, size, _ = stacked.shape
        adjacency: list[list[int]] = [[] for _ in range(count * size)]
        for first in range(count):
            for second in range(first + 1, count):
                similarity = functional.cosine_similarity(
                    stacked[first].unsqueeze(1), stacked[second].unsqueeze(0), dim=-1
                )
                rows, columns = torch.where(
                    similarity > self.config.similarity_threshold
                )
                for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
                    adjacency[first * size + row].append(second * size + column)
                    adjacency[second * size + column].append(first * size + row)
        # Breadth-first search over nodes in (client, prototype) order, as in the official code.
        visited = [False] * (count * size)
        components: list[list[int]] = []
        for node in range(count * size):
            if visited[node]:
                continue
            visited[node] = True
            queue, component = deque([node]), []
            while queue:
                current = queue.popleft()
                component.append(current)
                for neighbor in adjacency[current]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            components.append(component)
        flat = stacked.reshape(count * size, -1)
        clusters = sorted(
            (component for component in components if len(component) >= 2),
            key=len,
            reverse=True,
        )
        kept = min(len(clusters), int(size * self.config.gamma))
        shared = torch.zeros_like(stacked[0])
        for slot, component in enumerate(clusters[:kept]):
            shared[slot] = flat[component].mean(dim=0)
        isolated = [component[0] for component in components if len(component) == 1]
        remaining = size - kept
        if self.config.memory_fill == "none" or remaining == 0:
            return shared, None
        if self.config.memory_fill == "random_isolated":
            memory = shared.clone()
            chosen = torch.randperm(len(isolated))[:remaining].tolist()
            for offset, index in enumerate(chosen):
                memory[kept + offset] = flat[isolated[index]]
            return memory, None
        personalized = []
        for client in range(count):
            own = [node % size for node in isolated if node // size == client]
            memory = shared.clone()
            if own:
                scores = self._scores(
                    stacked=stacked,
                    usage=usages[client],
                    client=client,
                    own=own,
                    isolated=isolated,
                )
                order = (
                    torch.sort(scores, descending=True, stable=True)
                    .indices[:remaining]
                    .tolist()
                )
                for offset, index in enumerate(order):
                    memory[kept + offset] = stacked[client, own[index]]
            personalized.append(memory)
        return shared, personalized

    def _scores(
        self,
        *,
        stacked: Tensor,
        usage: Tensor,
        client: int,
        own: list[int],
        isolated: list[int],
    ) -> Tensor:
        count, size, _ = stacked.shape
        frequency = usage[own]
        highest = float(frequency.max())
        # The official code maps an all-zero usage to zero (Server.py:222-226); the paper leaves 0 / 0 undefined.
        utility = frequency / highest if highest > 0.0 else torch.zeros_like(frequency)
        candidates = functional.normalize(stacked[client, own], p=2, dim=-1)
        if self.config.reference == "code":
            others = [other for other in range(count) if other != client]
            if not others:
                return utility
            similarity = torch.stack(
                [
                    (
                        candidates @ functional.normalize(stacked[other], p=2, dim=-1).T
                    ).mean(dim=1)
                    for other in others
                ]
            ).mean(dim=0)
            return -similarity + utility
        pool = [node for node in isolated if node // size != client]
        if not pool:
            raise ValueError(
                "FeDPM paper score needs unclustered prototypes from another domain"
            )
        other = functional.normalize(
            stacked.reshape(count * size, -1)[pool], p=2, dim=-1
        )
        return utility - (candidates @ other.T).max(dim=1).values
