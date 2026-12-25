"""Forecast a sensor network whose decoder is guided by a prompt made from the network's own history.

Title: AutoFed: Personalized Federated Traffic Prediction via Adaptive Prompt
Authors: Zhao et al.
Venue: arXiv preprint, 2025
DOI: 10.48550/arXiv.2512.24625
Preprint: arXiv:2512.24625v3
Code: https://github.com/RS2002/AutoFed/tree/1a0317f243cf72b38e2802474d49d9f013fb9e6f
ID: 20038
Family: Model > Graph > Convolution
Tasks: Forecasting

The `AutoFed` strategy trains it.
Its input is every sensor of one network, as `data.source.combine: NodeConcat` lays them out, and calendar features are added to every sensor.
No road graph is needed: a trained embedding per sensor gives the links between sensors (AGCRN).

- `encoder` and `decoder`: graph-recurrent layers from the history to the horizon.
- `denoiser`: one linear map from a sensor's history to a code and one back; the reconstruction error joins the loss.
- `local_encoder`: summarizes the code of each sensor.
- `adapter`: turns the summaries into the prompt; clients share its linear maps and the denoiser.

The loss is the forecast loss plus `alpha` times the reconstruction's mean absolute error.
`alpha` is the reconstruction error over the forecast's mean absolute error, without a gradient.
Train with the `MAE` loss, as the authors do.

`reference` selects how the prompt guides the decoder:

| | `"code"` | `"paper"` |
|---|---|---|
| Decoder starts from | the encoder's state joined with the prompt | the encoder's state |
| First input | zeros | the prompt |
| Next inputs | the previous value: the true one in training, the forecast otherwise | the decoder's previous output |

`use_denoiser: false` is the paper's ablation: `local_encoder` reads the history itself.
The authors train on 12 steps in and 12 out with the defaults here.
"""

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NamedTuple

import torch
from torch import Tensor, nn

from kairots.layers.SensorLayout import sensor_layout
from kairots.limits import Range, check
from kairots.models.base import HiddenWidth, Model


class AutoFed(Model):
    GROUP = "Graph > Convolution"
    TASKS = ("Forecasting",)
    COVARIATES = ("past", "calendar")
    REQUIRES = {"learner.name": ("Gradient",)}
    columns: Tensor
    outputs: Tensor
    # The true horizon of the training batch, set by the learner.
    teacher: Tensor | None = None
    additional_loss: Tensor | None = None

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config):
        name: str = "AutoFed"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 12
        output_length: Annotated[int, Range(low=1)] = 12
        input_channels: Annotated[int, Range(low=1)] = 7
        output_channels: Annotated[int, Range(low=1)] = 7
        calendar_channels: Annotated[int, Range(low=0)] = 0
        # `<sensor>/<feature>` names in model order, filled from the data.
        channel_names: tuple[str, ...] = ()
        # Width of the states, the prompt and the sensor embedding.
        hidden: Annotated[int, Range(low=1)] = 64
        graph_layers: Annotated[int, Range(low=1)] = 1
        chebyshev_terms: Annotated[int, Range(low=2)] = 3
        reference: Literal["code", "paper"] = "code"
        use_denoiser: bool = True

        def __post_init__(self) -> None:
            check(self)
            if self.channel_names and len(self.channel_names) != self.input_channels:
                raise ValueError("AutoFed channel_names must name every input channel")

    config: Config

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        sensors, columns, outputs = sensor_layout(
            channel_names=config.channel_names,
            input_channels=config.input_channels,
            output_channels=config.output_channels,
        )
        self.register_buffer("columns", columns, persistent=False)
        self.register_buffer("outputs", outputs, persistent=False)
        hidden, joined = config.hidden, config.reference == "code"
        features = columns.shape[1] + config.calendar_channels
        forecast_width = outputs.shape[1]
        self.embedding = nn.Parameter(torch.empty(len(sensors), hidden))
        nn.init.xavier_normal_(self.embedding)
        self.denoiser = (
            _Denoiser(steps=config.input_length, features=features, hidden=hidden)
            if config.use_denoiser
            else None
        )
        self.adapter = nn.Sequential(
            OrderedDict(
                first=nn.Linear(hidden, hidden),
                norm=nn.BatchNorm1d(hidden),
                activation=nn.LeakyReLU(0.01),
                last=nn.Linear(hidden, hidden),
            )
        )
        self.encoder = recurrent_layers(config=config, features=features, width=hidden)
        self.local_encoder = recurrent_layers(
            config=config,
            features=hidden if config.use_denoiser else features,
            width=hidden,
        )
        width = 2 * hidden if joined else hidden
        self.decoder = recurrent_layers(
            config=config,
            features=features + forecast_width if joined else hidden,
            width=width,
        )
        self.head = nn.Sequential(
            nn.Linear(width, width),
            nn.LeakyReLU(0.01),
            nn.Linear(width, forecast_width),
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        teacher, self.teacher = self.teacher, None
        self.additional_loss = None
        if self.training and teacher is None:
            raise RuntimeError("AutoFed trains with learner Gradient only")
        history = batch_x[:, : config.input_length]
        # [batch, steps, sensors, features]
        values = history[..., self.columns]
        if config.calendar_channels:
            calendar = history[:, :, None, config.input_channels :]
            values = torch.cat(
                (values, calendar.expand(-1, -1, values.shape[2], -1)), dim=-1
            )
        truth = (
            teacher[..., self.outputs]
            if self.training and teacher is not None
            else None
        )
        supports = chebyshev_supports(
            embedding=self.embedding, terms=config.chebyshev_terms
        )
        code, restored = (
            (values, None) if self.denoiser is None else self.denoiser(values=values)
        )
        summary = self.encode(layers=self.local_encoder, values=code, supports=supports)
        prompt = self.adapter(summary.flatten(0, 1)).view_as(summary)
        state = self.encode(layers=self.encoder, values=values, supports=supports)
        forecast = self.decode(
            state=state,
            prompt=prompt,
            supports=supports,
            truth=truth,
            features=values.shape[-1],
        )
        if truth is not None and restored is not None:
            restoration = (restored - values).abs().mean()
            alpha = restoration / (forecast - truth).abs().mean()
            self.additional_loss = alpha.detach() * restoration
        # [batch, steps, sensors * targets], then the task's channel order.
        return forecast.flatten(2)[..., self.outputs.flatten().argsort()]

    def encode(self, *, layers: Any, values: Tensor, supports: Tensor) -> Tensor:
        """The last layer's final state, `[batch, sensors, hidden]`."""
        state = values
        for layer in layers:
            filters = layer.filters(embedding=self.embedding)
            state = values.new_zeros(*values[:, 0].shape[:-1], layer.width)
            states = []
            for step in values.unbind(1):
                state = layer(
                    values=step, state=state, supports=supports, filters=filters
                )
                states.append(state)
            values = torch.stack(states, dim=1)
        return state

    def decode(
        self,
        *,
        state: Tensor,
        prompt: Tensor,
        supports: Tensor,
        truth: Tensor | None,
        features: int,
    ) -> Tensor:
        """`[batch, steps, sensors, targets]`; every layer starts from the same state."""
        joined = self.config.reference == "code"
        if joined:
            state = torch.cat((state, prompt), dim=-1)
            # The authors' decoder has room for known future features and reads zeros there.
            blank = state.new_zeros(*state.shape[:-1], features)
            token = state.new_zeros(*state.shape[:-1], features + self.outputs.shape[1])
        else:
            token = blank = prompt
        states = [state] * len(self.decoder)
        filters: Any = [
            layer.filters(embedding=self.embedding)  # pyright: ignore[reportCallIssue]
            for layer in self.decoder
        ]
        forecasts = []
        for step in range(self.config.output_length):
            for index, layer in enumerate(self.decoder):
                token = states[index] = layer(
                    values=token,
                    state=states[index],
                    supports=supports,
                    filters=filters[index],
                )
            forecasts.append(self.head(token))
            if joined:
                previous = forecasts[-1] if truth is None else truth[:, step]
                token = torch.cat((blank, previous), dim=-1)
        return torch.stack(forecasts, dim=1)


class _Denoiser(nn.Module):
    """A code `[batch, steps, sensors, hidden]` of the history and the history rebuilt from it."""

    def __init__(self, *, steps: int, features: int, hidden: int) -> None:
        super().__init__()
        self.compress = nn.Linear(steps * features, steps * hidden)
        self.restore = nn.Linear(steps * hidden, steps * features)

    def forward(self, *, values: Tensor) -> tuple[Tensor, Tensor]:
        steps = values.shape[1]
        code = self.compress(values.transpose(1, 2).flatten(2))
        restored = self.restore(code)
        return (
            code.unflatten(-1, (steps, -1)).transpose(1, 2),
            restored.unflatten(-1, (steps, -1)).transpose(1, 2),
        )


class _Filters(NamedTuple):
    """Every sensor's own graph convolution: `[sensors, terms, features, width]` and `[sensors, width]`."""

    weight: Tensor
    bias: Tensor


class _FilterPool(nn.Module):
    """Writes a sensor's convolution weights from its embedding."""

    def __init__(
        self, *, embedding: int, terms: int, features: int, width: int
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(embedding, terms, features, width))
        self.bias = nn.Parameter(torch.zeros(embedding, width))
        nn.init.xavier_normal_(self.weight)

    def forward(self, *, embedding: Tensor) -> _Filters:
        return _Filters(
            weight=torch.einsum("nd,dkio->nkio", embedding, self.weight),
            bias=embedding @ self.bias,
        )


class _GraphRecurrentLayer(nn.Module):
    """One step of a GRU whose linear maps are graph convolutions (AGCRN)."""

    def __init__(
        self, *, embedding: int, terms: int, features: int, width: int
    ) -> None:
        super().__init__()
        self.width = width
        self.gates = _FilterPool(
            embedding=embedding,
            terms=terms,
            features=features + width,
            width=2 * width,
        )
        self.candidate = _FilterPool(
            embedding=embedding, terms=terms, features=features + width, width=width
        )

    def filters(self, *, embedding: Tensor) -> tuple[_Filters, _Filters]:
        return self.gates(embedding=embedding), self.candidate(embedding=embedding)

    def forward(
        self,
        *,
        values: Tensor,
        state: Tensor,
        supports: Tensor,
        filters: tuple[_Filters, _Filters],
    ) -> Tensor:
        gates, candidate = filters
        reset, update = (
            convolve(
                values=torch.cat((values, state), dim=-1),
                supports=supports,
                filters=gates,
            )
            .sigmoid()
            .chunk(2, dim=-1)
        )
        fresh = convolve(
            values=torch.cat((values, reset * state), dim=-1),
            supports=supports,
            filters=candidate,
        ).tanh()
        return update * state + (1 - update) * fresh


def recurrent_layers(
    *, config: AutoFed.Config, features: int, width: int
) -> nn.ModuleList:
    layers: Iterable[_GraphRecurrentLayer] = (
        _GraphRecurrentLayer(
            embedding=config.hidden,
            terms=config.chebyshev_terms,
            features=width if index else features,
            width=width,
        )
        for index in range(config.graph_layers)
    )
    return nn.ModuleList(layers)


def chebyshev_supports(*, embedding: Tensor, terms: int) -> Tensor:
    """`[terms, sensors, sensors]`: Chebyshev polynomials of the learned links."""
    links = (embedding @ embedding.T).relu().softmax(dim=1)
    supports = [torch.eye(len(links), device=links.device, dtype=links.dtype), links]
    for _ in range(terms - 2):
        supports.append(2 * links @ supports[-1] - supports[-2])
    return torch.stack(supports)


def convolve(*, values: Tensor, supports: Tensor, filters: _Filters) -> Tensor:
    spread = torch.einsum("knm,bmi->bnki", supports, values)
    return torch.einsum("bnki,nkio->bno", spread, filters.weight) + filters.bias
