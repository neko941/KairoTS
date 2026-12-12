"""Column concatenation: every client of the dataset becomes channels of one series.

Each client's channels are renamed `<client>/<channel>`.
The clients are inner-joined on `date`.
The result is one multivariate client.
It contains only dates that every client has.
There is no fill.
`channels` keeps only some dataset channels; empty keeps all of them.
The joined names must be declared in `input_channels`, because the model's width is set from the config before any data is read.
`RowConcat` is the inverse."""

from dataclasses import dataclass
from typing import Any

from kairots.data.combined.base import Joining

STATIONS = ("01300099999", "02490099999", "02498099999")


class ColumnConcat(Joining):
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Joining.Config):
        name: str = "ColumnConcat"
        # The joined channel names; the default is TinyWeather5K's.
        input_channels: tuple[str, ...] = tuple(
            f"{station}/{channel}"
            for station in STATIONS
            for channel in ("TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP")
        )

    @classmethod
    def channels(cls, *, config: Any, source: Any) -> tuple[str, ...]:
        return tuple(config.input_channels)
