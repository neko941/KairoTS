"""Feature join: the same timeline observed by different datasets, as one client.

`data.source` is joined with the datasets in `join_with`, each a source config of its own.
Every dataset must have one client.
The `input_channels` of each become `<dataset>/<channel>`.
The datasets are inner-joined on exact `date` matches.
The result holds only timestamps every dataset has.
There is no fill.
There is no nearest-time matching.
Nearest-time matching could read a later observation.
A duplicate `date` in a dataset raises, since its join partner would be ambiguous."""

from dataclasses import dataclass
from functools import reduce
from typing import Any

import polars as pl

from kairots.data.combined.base import Combine
from kairots.data.kinds.base import Source
from kairots.data.kinds.Composite import Composite
from kairots.registry import get


class FeatureJoin(Combine):
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(Combine.Config):
        name: str = "FeatureJoin"
        # The other datasets, written like `data.source`.
        join_with: tuple[Any, ...] = (
            {
                "name": "Electricity",
                "raw_path": "datasets/Electricity/raw",
                "input_channels": ("OT",),
            },
        )

        def __post_init__(self) -> None:
            if not self.join_with:
                raise ValueError("FeatureJoin needs a dataset in join_with")
            if any(isinstance(v, dict) and v.get("combine") for v in self.join_with):
                raise ValueError("a dataset in join_with cannot have its own combine")
            self.join_with = tuple(
                get(category="data/sources", name=values["name"]).Config(
                    **{
                        key: tuple(value) if isinstance(value, list) else value
                        for key, value in values.items()
                    }
                )
                if isinstance(values, dict)
                else values
                for values in self.join_with
            )

    @classmethod
    def sources(cls, *, config: Any) -> tuple[Any, ...]:
        return config.join_with

    @classmethod
    def channels(cls, *, config: Any, source: Any) -> tuple[str, ...]:
        names = tuple(
            f"{member.name}/{channel}"
            for member in (source, *config.join_with)
            for channel in member.input_channels
        )
        if len(set(names)) != len(names):
            raise ValueError("FeatureJoin channels repeat: join each dataset once")
        return names

    @classmethod
    def apply(cls, *, config: Any, source: Any, loaded: Source) -> Source:
        members = [(source, loaded)] + [
            (other, get(category="data/sources", name=other.name).load(config=other))
            for other in config.join_with
        ]
        frames = []
        for member_config, member in members:
            name = member_config.name
            if len(member.clients) != 1:
                raise ValueError(f"{name} has {len(member.clients)} clients, needs 1")
            ((_, frame),) = member.clients
            if frame.get_column("date").is_duplicated().any():
                raise ValueError(f"{name} has duplicate dates")
            frames.append(
                frame.select(
                    "date",
                    *[
                        pl.col(channel).alias(f"{name}/{channel}")
                        for channel in member_config.input_channels
                    ],
                )
            )
        joined = reduce(
            lambda left, right: left.join(right, on="date", how="inner"), frames
        ).sort("date")
        names = [member_config.name for member_config, _ in members]
        if joined.is_empty():
            raise ValueError(f"{names} share no dates")
        return Composite(
            name=cls.__name__,
            input_channels=cls.channels(config=config, source=source),
            timestamps={cls.__name__: tuple(joined.get_column("date").to_list())},
            clients=[(cls.__name__, joined)],
            manifest_fields={
                "raw_files": [
                    path
                    for _, member in members
                    for path in member.manifest_fields["raw_files"]
                ],
                "members": names,
            },
        )
