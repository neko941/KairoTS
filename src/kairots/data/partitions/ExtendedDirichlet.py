"""Allocate labels across clients with optional coverage and balance constraints.

Title: Convergence Analysis of Sequential Federated Learning on Heterogeneous Data
Authors: Li and Lyu
Venue: Conference on Neural Information Processing Systems, 2023
DOI: none
Preprint: arXiv:2311.03154v3
Code: https://github.com/liyipeng00/convergence/tree/5972d5c0692c0f8600711e37630b73ba09efe306
ID: 376
Family: Data > Partition
Tasks: Classification

Omitted coverage, balancing, rounding, and minimum-size settings follow the liyipeng00/convergence revision.
The pinned revision is 5972d5c0692c0f8600711e37630b73ba09efe306.
See sim/data/partition.py:ExDirPartitioner.
Both rejection loops retain the author's stopping rules.
Data rows are sorted by sample and step for the store; randomness uses an isolated default_rng(seed).
Class coverage is `max(classes_per_client * num_clients // num_classes // 5, 1)`, and each client gets at least 10 samples.
The label assignment stays fixed while sample counts are redrawn, and both loops are unbounded.
Invalid coverage, insufficient samples and numerically empty draws raise errors.
Identical seeds do not reproduce the official code's global NumPy streams.
"""

from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import polars as pl

from kairots.data.partitions._labeled import Concentrated, Coverage, Labeled
from kairots.limits import Range, check


class ExtendedDirichlet(Labeled):
    @dataclass(kw_only=True)
    class Config(Coverage.Config, Concentrated.Config):
        name: str = "ExtendedDirichlet"
        alpha: Annotated[float, Range(low=0, low_open=True, finite=True)] = 10.0

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def clients(self, *, source: Any) -> list[tuple[int, str, pl.DataFrame]]:
        frame, labeled = self.samples(source=source, partition="ExtendedDirichlet")
        labels = sorted(labeled["label"].unique().to_list())
        count = self.config.num_clients
        per_client = self.config.classes_per_client
        if per_client > len(labels) or count * per_client < len(labels):
            raise ValueError(
                "ExtendedDirichlet classes_per_client cannot cover all labels"
            )
        if len(labeled) < 10 * count:
            raise ValueError("ExtendedDirichlet needs at least 10 samples per client")
        generator = np.random.default_rng(self.config.seed)
        minimum = max(per_client * count // len(labels) // 5, 1)
        # shortcut: author rejection loops; revisit if preparation stalls.
        while True:
            members: dict[Any, list[int]] = {label: [] for label in labels}
            for client_id in range(count):
                for index in generator.choice(len(labels), per_client, replace=False):
                    members[labels[index]].append(client_id)
            if min(map(len, members.values())) >= minimum:
                break
        available = [0] * count
        for label, member_ids in members.items():
            size = labeled.filter(pl.col("label") == label).height
            for client_id in member_ids:
                available[client_id] += size
        if min(available) < 10:
            raise ValueError(
                "ExtendedDirichlet assigned labels cannot supply 10 samples per client"
            )
        while True:
            assigned: list[list[Any]] = [[] for _ in range(count)]
            for label in labels:
                sample_ids = labeled.filter(pl.col("label") == label)[
                    "sample"
                ].to_list()
                generator.shuffle(sample_ids)
                proportions = generator.dirichlet([self.config.alpha] * count)
                proportions *= [
                    len(assigned[client_id]) < len(labeled) / count
                    and client_id in members[label]
                    for client_id in range(count)
                ]
                total = proportions.sum()
                if not np.isfinite(total) or total <= 0:
                    raise ValueError("ExtendedDirichlet balanced proportions vanished")
                cuts = (np.cumsum(proportions / total) * len(sample_ids)).astype(int)[
                    :-1
                ]
                if cuts.size and cuts[-1] != len(sample_ids):
                    cuts[members[label][-1] :] = len(sample_ids)
                for client_id, sample_slice in enumerate(np.split(sample_ids, cuts)):
                    assigned[client_id].extend(sample_slice.tolist())
            if min(map(len, assigned)) >= 10:
                return self.materialize(source=source, frame=frame, assigned=assigned)
