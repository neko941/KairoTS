"""Row concatenation: every channel of every client becomes its own univariate client.

Clients are named `<dataset>/<client>/<channel>` and hold one channel, `value`.
`channels` keeps only some channels; empty splits all of them.
`ColumnConcat` is the inverse."""

from dataclasses import dataclass
from typing import Any

import polars as pl

from kairots.data.combined.base import Selecting
from kairots.data.kinds.base import Source
from kairots.data.kinds.Composite import Composite


class RowConcat(Selecting):
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Selecting.Config):
        name: str = "RowConcat"

    @classmethod
    def channels(cls, *, config: Any, source: Any) -> tuple[str, ...]:
        return ("value",)

    @classmethod
    def apply(cls, *, config: Any, source: Any, loaded: Source) -> Source:
        channels = cls.selected(config=config, loaded=loaded)
        clients = [
            (
                f"{loaded.name}/{name}/{channel}",
                frame.select("date", pl.col(channel).alias("value")),
            )
            for name, frame in loaded.clients
            for channel in channels
        ]
        return Composite(
            name=cls.__name__,
            input_channels=cls.channels(config=config, source=source),
            timestamps={
                name: tuple(frame.get_column("date").to_list())
                for name, frame in clients
            },
            clients=clients,
            manifest_fields={
                "raw_files": loaded.manifest_fields["raw_files"],
                "member": loaded.name,
                "frequency": loaded.manifest_fields.get("frequency"),
            },
        )
