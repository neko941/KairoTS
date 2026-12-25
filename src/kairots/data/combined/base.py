"""Contracts of `data.source.combine`: turn the configured dataset into another arrangement of clients and channels."""

from dataclasses import dataclass
from functools import reduce
from typing import Any

import polars as pl

from kairots.data.kinds.base import Source
from kairots.data.kinds.Composite import Composite


class Combine:
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Config:
        name: str = ""

    @classmethod
    def channels(cls, *, config: Any, source: Any) -> tuple[str, ...]:
        """Channel names after combining, known from the configs without reading data."""
        raise NotImplementedError

    @classmethod
    def sources(cls, *, config: Any) -> tuple[Any, ...]:
        """Configs of the datasets read besides `data.source`."""
        return ()

    @classmethod
    def apply(cls, *, config: Any, source: Any, loaded: Source) -> Source:
        """Combine `loaded`, the dataset read with the `source` config."""
        raise NotImplementedError


class Selecting(Combine):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Config(Combine.Config):
        # Dataset channels to use; empty uses all of them.
        channels: tuple[str, ...] = ()

    @staticmethod
    def selected(*, config: Any, loaded: Source) -> tuple[str, ...]:
        channels = tuple(config.channels) or tuple(loaded.input_channels)
        unknown = set(channels) - set(loaded.input_channels)
        if unknown:
            raise ValueError(f"{loaded.name} has no channels {sorted(unknown)}")
        return channels


class Joining(Selecting):
    """One client whose channels are every client's, named `<client>/<channel>` and joined on `date`."""

    ABSTRACT = True

    @staticmethod
    def _clients(*, config: Any, loaded: Source) -> list[tuple[str, pl.DataFrame]]:
        return loaded.clients

    @classmethod
    def apply(cls, *, config: Any, source: Any, loaded: Source) -> Source:
        channels = cls.selected(config=config, loaded=loaded)
        expected = cls.channels(config=config, source=source)
        clients = cls._clients(config=config, loaded=loaded)
        for name, frame in clients:
            # A repeated date would join with every partner row and multiply them.
            if frame.get_column("date").is_duplicated().any():
                raise ValueError(f"{loaded.name} client {name} has duplicate dates")
        frames = [
            frame.select(
                "date",
                *[pl.col(channel).alias(f"{name}/{channel}") for channel in channels],
            )
            for name, frame in clients
        ]
        joined = reduce(
            lambda left, right: left.join(right, on="date", how="inner"), frames
        ).sort("date")
        columns = [column for column in joined.columns if column != "date"]
        if columns != list(expected):
            raise ValueError(
                f"{loaded.name} columns {columns} differ from input_channels "
                f"{list(expected)}"
            )
        return Composite(
            name=cls.__name__,
            input_channels=expected,
            timestamps={loaded.name: tuple(joined.get_column("date").to_list())},
            clients=[(loaded.name, joined)],
            manifest_fields={
                "raw_files": loaded.manifest_fields["raw_files"],
                "member": loaded.name,
                "frequency": loaded.manifest_fields.get("frequency"),
            },
        )
