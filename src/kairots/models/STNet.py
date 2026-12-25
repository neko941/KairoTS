"""Forecast every sensor of a road network from shared traffic patterns and the network's own layout.

Title: Personalized Federated Learning for Cross-City Traffic Prediction
Authors: Zhang et al.
Venue: International Joint Conference on Artificial Intelligence, 2024
DOI: 10.24963/ijcai.2024/611
Preprint: none
Code: https://github.com/ZYuSdu/pFedCTP/tree/e4cc5c4ffe12cc7d7b04c0c0922828b563bfaada
ID: 150283
Family: Model > Graph > Convolution, Model > Graph > Attention
Tasks: Forecasting

The paper calls the model ST-Net and trains it with the `pFedCTP` strategy.
Its input is every sensor of one road network, as `data.source.combine: NodeConcat` lays them out.
No weight depends on the number of sensors, so cities of different sizes can share weights.

- `pattern`: a GRU summarizes each sensor's history, attention relates the summaries, and two linear maps give the traffic pattern.
- `structure`: a graph convolution over the return probabilities of a random walk on the roads.
- `spatial`: graph attention from each sensor to its road neighbors.
- `hypernetwork`: writes a weight matrix and a bias from the graph attention output and applies them to it.
- `head`: one linear map from the three results to the horizon.

The roads come from the data source's own graph, with every road read in both directions unless `undirected` is false.
Calendar features of the task are added to the inputs of every sensor.

`reference: "code"` follows the authors' code in three places where the paper differs:

- Attention relates the windows of a batch instead of the sensors of a window, so a forecast depends on the other windows scored with it.
- Only the first window of a batch sees its roads in the graph attention.
- The hypernetwork writes a diagonal matrix and one bias for the whole horizon.

`use_pattern`, `use_structure` and `use_hypernetwork` set to false give the paper's three ablations.
The authors train against targets in the data's own units; here targets are scaled like the inputs.
The paper's setting is 12 steps in, 6 out, `hidden` 32 and one graph layer; the code's default is `hidden` 16.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn

from kairots.layers.SensorLayout import sensor_layout
from kairots.limits import Range, check
from kairots.models.base import HiddenWidth, Model
from kairots.registry import get


class STNet(Model):
    GROUP = ("Graph > Convolution", "Graph > Attention")
    TASKS = ("Forecasting",)
    COVARIATES = ("past", "calendar")
    roads: Tensor
    walk: Tensor
    columns: Tensor
    outputs: Tensor

    @staticmethod
    def validate(*, experiment: Any) -> None:
        for member in experiment.groups or (experiment,):
            if member.model.network is None:
                raise ValueError(
                    f"STNet reads a road graph, and {member.data.source.name} has none; "
                    "use a source with a graph and data.source.combine NodeConcat"
                )

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config):
        name: str = "STNet"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 12
        output_length: Annotated[int, Range(low=1)] = 6
        input_channels: Annotated[int, Range(low=1)] = 7
        output_channels: Annotated[int, Range(low=1)] = 7
        calendar_channels: Annotated[int, Range(low=0)] = 0
        # `<sensor>/<feature>` names in model order, filled from the data.
        channel_names: tuple[str, ...] = ()
        # Source name, variant and path whose graph the model reads, filled from the data.
        network: dict[str, str] | None = None
        undirected: bool = True
        hidden: Annotated[int, Range(low=1)] = 32
        graph_layers: Annotated[int, Range(low=0)] = 1
        attention_heads: Annotated[int, Range(low=1)] = 4
        graph_heads: Annotated[int, Range(low=1)] = 3
        graph_dropout: Annotated[float, Range(low=0, high=1, high_open=True)] = 0.1
        reference: Literal["paper", "code"] = "paper"
        use_pattern: bool = True
        use_structure: bool = True
        use_hypernetwork: bool = True

        def __post_init__(self) -> None:
            check(self)
            if self.hidden % self.attention_heads:
                raise ValueError("STNet hidden must divide evenly across heads")
            if self.channel_names and len(self.channel_names) != self.input_channels:
                raise ValueError("STNet channel_names must name every input channel")

    config: Config

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        sensors, columns, outputs = sensor_layout(
            channel_names=config.channel_names,
            input_channels=config.input_channels,
            output_channels=config.output_channels,
        )
        roads = road_matrix(config=config, sensors=sensors)
        width = config.output_length * outputs.shape[1]
        for name, value in (
            ("columns", columns),
            ("outputs", outputs),
            ("roads", roads),
            ("walk", return_probabilities(roads=roads, steps=config.hidden)),
        ):
            self.register_buffer(name, value, persistent=False)
        features = columns.shape[1] + config.calendar_channels
        self.pattern = _TrafficPattern(config=config, features=features, width=width)
        self.structure = (
            _RoadStructure(config=config, width=width) if config.use_structure else None
        )
        self.spatial = _GraphAttention(
            features=config.hidden,
            width=width,
            heads=config.graph_heads,
            dropout=config.graph_dropout,
        )
        self.hypernetwork = (
            _HyperNetwork(width=width, full=config.reference == "paper")
            if config.use_hypernetwork
            else None
        )
        parts = 1 + config.use_pattern + config.use_structure
        self.head = nn.Linear(parts * width, width)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        history = batch_x[:, : config.input_length]
        # [batch, sensors, steps, features]
        values = history[..., self.columns].transpose(1, 2)
        if config.calendar_channels:
            calendar = history[:, None, :, config.input_channels :]
            values = torch.cat(
                (values, calendar.expand(-1, values.shape[1], -1, -1)), dim=-1
            )
        summary, pattern = self.pattern(values=values)
        spatial = self.spatial(
            features=summary,
            roads=self.roads,
            first_only=config.reference == "code",
        )
        if self.hypernetwork is not None:
            spatial = self.hypernetwork(features=spatial)
        parts = [spatial]
        if self.structure is not None:
            structure = self.structure(walk=self.walk, roads=self.roads)
            parts.insert(0, structure.expand(len(batch_x), -1, -1))
        if config.use_pattern:
            parts.insert(len(parts) - 1, pattern)
        output = self.head(torch.cat(parts, dim=-1))
        # [batch, steps, sensors * targets], then the task's channel order.
        output = output.unflatten(-1, (config.output_length, -1)).transpose(1, 2)
        return output.flatten(2)[..., self.outputs.flatten().argsort()]


class _TrafficPattern(nn.Module):
    """Sensor summaries `[batch, sensors, hidden]` and the traffic pattern `[batch, sensors, width]`."""

    def __init__(self, *, config: STNet.Config, features: int, width: int) -> None:
        super().__init__()
        hidden = config.hidden
        self.over_windows = config.reference == "code"
        self.gru = nn.GRU(features, 1, batch_first=True)
        self.lift = nn.Linear(config.input_length, hidden)
        self.attention = nn.MultiheadAttention(
            hidden, config.attention_heads, batch_first=True
        )
        self.expand = nn.Linear(2 * hidden, hidden)
        self.contract = nn.Linear(hidden, width)

    def forward(self, *, values: Tensor) -> tuple[Tensor, Tensor]:
        states, _ = self.gru(values.flatten(0, 1))
        summary = self.lift(states.squeeze(-1).unflatten(0, values.shape[:2]))
        tokens = summary.transpose(0, 1) if self.over_windows else summary
        related, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        if self.over_windows:
            related = related.transpose(0, 1)
        joined = torch.cat((summary, related), dim=-1)
        return summary, self.contract(self.expand(joined))


class _RoadStructure(nn.Module):
    """Graph convolutions over the random walk's return probabilities, `[sensors, width]`."""

    def __init__(self, *, config: STNet.Config, width: int) -> None:
        super().__init__()
        wide = 2 * config.hidden
        self.embedding = nn.Linear(config.hidden, wide)
        self.weights = nn.ModuleList(
            nn.Linear(wide, wide, bias=False) for _ in range(config.graph_layers)
        )
        for weight in self.weights:
            nn.init.xavier_uniform_(weight.weight)  # pyright: ignore[reportArgumentType]
        self.biases = nn.ParameterList(
            torch.zeros(wide) for _ in range(config.graph_layers)
        )
        self.contract = nn.Linear(wide, width)

    def forward(self, *, walk: Tensor, roads: Tensor) -> Tensor:
        linked = roads.to(walk.dtype).fill_diagonal_(1.0)
        degree = linked.sum(0).rsqrt()
        # Row: the sensor that receives.
        spread = (degree[:, None] * linked * degree).T
        hidden = self.embedding(walk)
        for weight, bias in zip(self.weights, self.biases, strict=True):
            hidden = torch.tanh(spread @ weight(hidden) + bias)
        return self.contract(hidden)


class _GraphAttention(nn.Module):
    """Each sensor attends to the sensors whose roads lead to it and to itself; heads are averaged."""

    def __init__(
        self, *, features: int, width: int, heads: int, dropout: float
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(features, heads * width, bias=False)
        # The leading 1 matters to `pFedCTP`, whose similarity runs over the first axis.
        self.source = nn.Parameter(torch.empty(1, heads, width))
        self.receiver = nn.Parameter(torch.empty(1, heads, width))
        for weight in (self.projection.weight, self.source, self.receiver):
            nn.init.xavier_uniform_(weight)
        self.bias = nn.Parameter(torch.zeros(width))
        self.dropout = nn.Dropout(dropout)

    def forward(self, *, features: Tensor, roads: Tensor, first_only: bool) -> Tensor:
        # [batch, sensors, heads, width]
        hidden = self.projection(features).unflatten(-1, self.source.shape[1:])
        source = (hidden * self.source).sum(-1).transpose(1, 2)
        receiver = (hidden * self.receiver).sum(-1).transpose(1, 2)
        # shortcut: a dense [sensors, sensors] score per head and window; use an edge
        # list if networks of several thousand sensors are needed.
        scores = nn.functional.leaky_relu(
            receiver[..., None] + source[..., None, :], negative_slope=0.2
        )
        itself = torch.eye(len(roads), dtype=torch.bool, device=roads.device)
        linked = (roads.T | itself).expand(len(features), 1, -1, -1)
        if first_only:
            linked = torch.cat((linked[:1], itself.expand_as(linked[1:])))
        weights = scores.masked_fill(~linked, -torch.inf).softmax(-1)
        return (self.dropout(weights) @ hidden.transpose(1, 2)).mean(1) + self.bias


class _HyperNetwork(nn.Module):
    """A linear map whose weights are written from its own input."""

    def __init__(self, *, width: int, full: bool) -> None:
        super().__init__()
        self.full = full
        self.weight = nn.Linear(width, width * width if full else width)
        self.shift = nn.Linear(width, width if full else 1)

    def forward(self, *, features: Tensor) -> Tensor:
        weight = self.weight(features)
        if self.full:
            weight = weight.unflatten(-1, (features.shape[-1], -1))
            product = (weight @ features[..., None]).squeeze(-1)
        else:
            product = weight * features
        return product + self.shift(features)


def road_matrix(*, config: STNet.Config, sensors: list[str]) -> Tensor:
    """`[sensors, sensors]`, true where a road leads from the row's sensor to the column's."""
    roads = torch.zeros(len(sensors), len(sensors), dtype=torch.bool)
    if config.network is None:
        return roads
    source = get(category="data/sources", name=config.network["name"])
    if not all(name.isdecimal() for name in sensors):
        raise ValueError(
            "STNet needs channels named `<sensor>/<feature>`; "
            "set data.source.combine to NodeConcat"
        )
    position = {int(name): index for index, name in enumerate(sensors)}
    for start, end, *_ in source.graph(config=source.Config(**config.network)):
        if start in position and end in position and start != end:
            roads[position[int(start)], position[int(end)]] = True
    return roads | roads.T if config.undirected else roads


def return_probabilities(*, roads: Tensor, steps: int) -> Tensor:
    """`[sensors, steps]`: the chance that a random walk is back at its start after 1 to `steps` moves."""
    linked = roads.float()
    move = linked / linked.sum(1).clamp(min=1)
    walked = move
    chances = [walked.diagonal()]
    for _ in range(steps - 1):
        walked = walked @ move
        chances.append(walked.diagonal())
    return torch.stack(chances, dim=-1)
