"""Token, calendar and optional positional embedding of the Autoformer code base (thuml/Autoformer `layers/Embed.py`).

Values pass through a circular kernel-3 convolution without bias (`TokenEmbedding`).
`positional` adds the sinusoidal position of each step (`DataEmbedding`); without it this is `DataEmbedding_wo_pos`.
Calendar marks are embedded by `calendar_embedding`:

- `timeF`: a bias-free linear map of the [-0.5, 0.5] features (the official default).
- `fixed`: frozen sinusoidal tables per month, day, weekday, hour and quarter-hour, summed.
- `learned`: the same tables as trainable `nn.Embedding`s.

`fixed` and `learned` need the marks ordered MonthOfYear, DayOfMonth, DayOfWeek, HourOfDay, optionally MinuteOfHour; they are mapped back to integers.
With `calendar_channels` 0 no calendar is embedded."""

import math
from typing import Any, Literal

import torch
from torch import Tensor, nn

from kairots.layers.PositionalEmbedding import PositionalEmbedding

CATEGORICAL = ("MonthOfYear", "DayOfMonth", "DayOfWeek", "HourOfDay", "MinuteOfHour")
# Table sizes, normalized-feature scales and offsets per categorical mark.
_SIZES = (13, 32, 7, 24, 4)
_SCALES = (11, 30, 6, 23, 59)
_OFFSETS = (1, 1, 0, 0, 0)


def validate_calendar(*, experiment: Any, embedding: str) -> None:
    """`fixed` and `learned` calendar tables need the categorical mark order."""
    calendar = tuple(getattr(experiment.task, "calendar", ()))
    if (
        embedding != "timeF"
        and calendar
        and calendar
        not in (
            CATEGORICAL[:4],
            CATEGORICAL,
        )
    ):
        raise ValueError(
            "fixed or learned calendar embedding needs calendar ordered "
            "MonthOfYear, DayOfMonth, DayOfWeek, HourOfDay, optionally MinuteOfHour"
        )


def split_input(
    *, batch_x: Tensor, config: Any
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """History values [B, L, C] and the encoder and decoder calendar marks."""
    if not config.calendar_channels:
        return batch_x[:, : config.input_length], None, None
    history = batch_x[:, : config.input_length, : config.input_channels]
    marks = batch_x[..., config.input_channels :]
    start = config.input_length - config.label_length
    return history, marks[:, : config.input_length], marks[:, start:]


def _sinusoid(*, rows: int, d_model: int) -> Tensor:
    positions = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    scales = (
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * -(math.log(10000.0) / d_model)
    ).exp()
    table = torch.zeros(rows, d_model)
    table[:, 0::2] = torch.sin(positions * scales)
    table[:, 1::2] = torch.cos(positions * scales)
    return table


class DataEmbedding(nn.Module):
    def __init__(
        self,
        *,
        input_channels: int,
        d_model: int,
        dropout: float,
        calendar_channels: int,
        calendar_embedding: Literal["timeF", "fixed", "learned"],
        positional: bool,
    ) -> None:
        super().__init__()
        self.value = nn.Conv1d(
            input_channels,
            d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.value.weight, mode="fan_in", nonlinearity="leaky_relu"
        )
        self.position = PositionalEmbedding(d_model=d_model) if positional else None
        self.linear = None
        self.tables = nn.ModuleList()
        if calendar_channels and calendar_embedding == "timeF":
            self.linear = nn.Linear(calendar_channels, d_model, bias=False)
        elif calendar_channels:
            for size in _SIZES[:calendar_channels]:
                table = nn.Embedding(size, d_model)
                if calendar_embedding == "fixed":
                    table.weight = nn.Parameter(
                        _sinusoid(rows=size, d_model=d_model), requires_grad=False
                    )
                self.tables.append(table)
        self.dropout = nn.Dropout(dropout)

    def calendar(self, *, marks: Tensor) -> Tensor:
        """Calendar embedding alone (no dropout), as `TemporalEmbedding` or `TimeFeatureEmbedding`."""
        if self.linear is not None:
            return self.linear(marks)
        embedded = []
        for index, table in enumerate(self.tables):
            categories = (
                (marks[..., index] + 0.5) * _SCALES[index]
            ).round().long() + _OFFSETS[index]
            if index == 4:
                categories = categories // 15
            embedded.append(table(categories))
        return torch.stack(embedded).sum(dim=0)

    def forward(self, *, features: Tensor, marks: Tensor | None) -> Tensor:
        embedded = self.value(features.transpose(1, 2)).transpose(1, 2)
        if self.position is not None:
            embedded = embedded + self.position(features=features)
        if marks is not None and (self.linear is not None or len(self.tables)):
            embedded = embedded + self.calendar(marks=marks)
        return self.dropout(embedded)
