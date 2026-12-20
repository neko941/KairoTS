"""Read labeled panels and materialize disjoint sample assignments.

With official folds (a `fold` column), only non-test samples are dealt.
Each label's test samples are then split in equal contiguous parts among the clients holding that label, in client order.
So the clients' test sets together are the whole test fold, each sample once, and follow their labels.
This is the HeteroFL official code's test split (`non_iid(dataset['test'], num_users, label_split)`).
A test label no client holds is split among all clients."""

from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import polars as pl

from kairots.limits import Range


class Labeled:
    """Shared labeled partition operations included in prepared-data fingerprints."""

    @dataclass(kw_only=True)
    class Config:
        name: str = "Labeled"
        num_clients: Annotated[int, Range(low=1)] = 2
        seed: int = 0

    @staticmethod
    def samples(*, source: Any, partition: str) -> tuple[pl.DataFrame, pl.DataFrame]:
        if not source.clients:
            raise ValueError(f"{partition} has no samples")
        frame = pl.concat([frame for _, frame in source.clients])
        if "sample" not in frame.columns:
            raise ValueError(
                f"{partition} deals samples; use PerFile for continuous series"
            )
        if "label" not in frame.columns:
            raise ValueError(
                f"{partition} deals labeled samples; source needs a label column"
            )
        if frame["sample"].null_count():
            raise ValueError(f"{partition} requires a sample ID for every row")
        if frame["label"].null_count():
            raise ValueError(f"{partition} requires a label for every sample")
        unique = frame.select("sample", "label").unique(maintain_order=True)
        if unique["sample"].n_unique() != len(unique):
            raise ValueError(f"{partition} requires exactly one label per sample")
        if "fold" in frame.columns:
            test = frame.filter(pl.col("fold") == "test").get_column("sample").unique()
            unique = unique.filter(~pl.col("sample").is_in(test.implode()))
        return frame, unique

    @staticmethod
    def materialize(
        *, source: Any, frame: pl.DataFrame, assigned: list[list[Any]]
    ) -> list[tuple[int, str, pl.DataFrame]]:
        if "fold" in frame.columns:
            assigned = [list(sample_ids) for sample_ids in assigned]
            labels = frame.select("sample", "label", "fold").unique(maintain_order=True)
            held: dict[Any, list[int]] = {}
            for client_id, sample_ids in enumerate(assigned):
                for label in labels.filter(pl.col("sample").is_in(sample_ids))[
                    "label"
                ].unique():
                    held.setdefault(label, []).append(client_id)
            test = labels.filter(pl.col("fold") == "test")
            for label in sorted(test["label"].unique().to_list()):
                owners = held.get(label, list(range(len(assigned))))
                sample_ids = test.filter(pl.col("label") == label)["sample"].to_list()
                for client_id, part in zip(
                    owners,
                    np.array_split(np.array(sample_ids), len(owners)),
                    strict=True,
                ):
                    assigned[client_id].extend(part.tolist())
        return [
            (
                client_id,
                f"{source.name}/{client_id}",
                frame.filter(pl.col("sample").is_in(sample_ids)).sort("sample", "step"),
            )
            for client_id, sample_ids in enumerate(assigned)
        ]


class Coverage:
    @dataclass(kw_only=True)
    class Config(Labeled.Config):
        name: str = "Coverage"
        classes_per_client: Annotated[int, Range(low=1)] = 2


class Concentrated:
    @dataclass(kw_only=True)
    class Config(Labeled.Config):
        name: str = "Concentrated"
        alpha: Annotated[float, Range(low=0, low_open=True, finite=True)] = 0.5
