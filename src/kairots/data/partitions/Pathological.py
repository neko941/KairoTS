"""Sort examples by label and distribute shards among clients.

Title: Communication-Efficient Learning of Deep Networks from Decentralized Data
Authors: McMahan et al.
Venue: International Conference on Artificial Intelligence and Statistics, 2017
DOI: none
Preprint: arXiv:1602.05629v4
Code: none
ID: 7846
Family: Data > Partition
Tasks: Classification, Language modeling

Section 3 divides sorted MNIST labels into 200 equal shards and randomly gives two to each of 100 clients.
Shard counts generalize through num_clients and shards_per_client.
Within-label ties preserve source order; randomness uses an isolated default_rng(seed).
Indivisible sample counts fail rather than lose rows.
`ClassPerClient` is the fixed-label-count alternative.
"""

from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import polars as pl

from kairots.data.partitions._labeled import Labeled
from kairots.limits import Range, check


class Pathological(Labeled):
    @dataclass(kw_only=True)
    class Config(Labeled.Config):
        name: str = "Pathological"
        shards_per_client: Annotated[int, Range(low=1)] = 2

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def clients(self, *, source: Any) -> list[tuple[int, str, pl.DataFrame]]:
        frame, labeled = self.samples(source=source, partition="Pathological")
        count = self.config.num_clients * self.config.shards_per_client
        if not len(labeled) or len(labeled) % count:
            raise ValueError(
                "Pathological needs equal nonempty shards; "
                "sample count must be divisible by total shards"
            )
        sample_ids = labeled.sort("label", maintain_order=True)["sample"].to_list()
        size = len(sample_ids) // count
        order = np.random.default_rng(self.config.seed).permutation(count)
        assigned = [
            [
                sample
                for shard in shards
                for sample in sample_ids[shard * size : (shard + 1) * size]
            ]
            for shards in order.reshape(
                self.config.num_clients, self.config.shards_per_client
            )
        ]
        return self.materialize(source=source, frame=frame, assigned=assigned)
