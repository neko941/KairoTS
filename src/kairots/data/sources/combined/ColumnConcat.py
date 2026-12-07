"""Column concatenation: every client of a member source becomes channels of one series.

Each member client's channels are renamed `<client>/<channel>`.
The clients are inner-joined on `date`.
The result is one multivariate client.
It contains only dates that every member client has.
There is no fill.
`channels` keeps only some member channels; empty keeps all of them.
Channel names must be declared in `input_channels`.
The model's width is set from the config before any data is read.
`RowConcat` is the inverse.
Subclasses change what counts as a member client by overriding `_clients` (`NodeConcat` splits a network by node)."""

from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any

import polars as pl

from kairots.data.kinds.base import SingleMember
from kairots.data.kinds.Composite import Composite
from kairots.registry import get

STATIONS = ("01300099999", "02490099999", "02498099999")


@dataclass(kw_only=True)
class ColumnConcat(Composite):
    GROUP = "Composition"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(SingleMember.Config):
        name: str = "ColumnConcat"
        member: str = "TinyWeather5K"
        # The member's variant, such as `PEMS08` of `PeMS`; empty keeps its default.
        variant: str = ""
        # The member's raw directory.
        raw_path: str = "datasets/Weather5K/raw"
        # Member channels to keep per client; empty keeps all of them.
        channels: tuple[str, ...] = ()
        input_channels: tuple[str, ...] = tuple(
            f"{station}/{channel}"
            for station in STATIONS
            for channel in ("TMP", "DEW", "WND_ANGLE", "WND_RATE", "SLP")
        )

    @staticmethod
    def _member(*, config: Config) -> tuple[Any, Any]:
        member_type = get(category="data/sources", name=config.member)
        extra = {"variant": config.variant} if config.variant else {}
        return member_type, member_type.Config(raw_path=config.raw_path, **extra)

    @staticmethod
    def _clients(*, member: Any) -> list[tuple[str, pl.DataFrame]]:
        return member.clients

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        member_type, member_config = cls._member(config=config)
        return member_type.raw_files(config=member_config)

    @classmethod
    def download(cls, *, config: Config) -> None:
        member_type, member_config = cls._member(config=config)
        member_type.download(config=member_config)

    @classmethod
    def load(cls, *, config: Config) -> ColumnConcat:
        member_type, member_config = cls._member(config=config)
        member = member_type.load(config=member_config)
        channels = tuple(config.channels) or member.input_channels
        unknown = set(channels) - set(member.input_channels)
        if unknown:
            raise ValueError(f"{member.name} has no channels {sorted(unknown)}")
        frames = [
            frame.select(
                "date",
                *[pl.col(channel).alias(f"{name}/{channel}") for channel in channels],
            )
            for name, frame in cls._clients(member=member)
        ]
        joined = reduce(
            lambda left, right: left.join(right, on="date", how="inner"), frames
        ).sort("date")
        columns = [column for column in joined.columns if column != "date"]
        if columns != list(config.input_channels):
            raise ValueError(
                f"{member.name} columns {columns} differ from input_channels "
                f"{list(config.input_channels)}"
            )
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={member.name: tuple(joined.get_column("date").to_list())},
            clients=[(member.name, joined)],
            manifest_fields={
                "raw_files": member.manifest_fields["raw_files"],
                "member": member.name,
                "frequency": member.manifest_fields.get("frequency"),
            },
        )
