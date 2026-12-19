"""Index and gather fixed windows from one client tensor."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class Offline:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Offline"
        # Shuffled (training) batches drop the final short batch, as the benchmark
        # data loaders do; evaluation batches never drop windows.
        drop_last: bool = False
        # Unshuffled (evaluation) batches drop the final short batch too, as the
        # TSLib-style validation and test loaders do (`drop_last=True`); every
        # unshuffled pass is affected.
        drop_last_evaluation: bool = False
        # Panel training draws windows with replacement, each class equally likely
        # (torch `WeightedRandomSampler` with inverse class-frequency weights).
        class_balanced: bool = False

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def batches(
        self,
        *,
        values: Tensor,
        windows: list[tuple[int, int]],
        input_length: int,
        output_length: int,
        offset_length: int,
        batch_size: int,
        shuffle: bool,
        generator: torch.Generator,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        # Panel data: values is [samples, steps, channels] and a window is
        # (sample, label). Series: a window is (start, target) row offsets.
        first, second = torch.tensor(windows, dtype=torch.long).reshape(-1, 2).T
        if values.dim() != 3 and len(windows) and int(first.min()) < 0:
            # A padded input (`TestFold.pad_input`) reads NaN before the series.
            lead = -int(first.min())
            values = torch.cat(
                (values.new_full((lead, *values.shape[1:]), float("nan")), values)
            )
            first, second = first + lead, second + lead
        if shuffle and self.config.class_balanced and values.dim() == 3:
            counts = torch.bincount(second)
            order = torch.multinomial(
                1.0 / counts[second].double(),
                len(windows),
                replacement=True,
                generator=generator,
            )
        elif shuffle:
            order = torch.randperm(len(windows), generator=generator)
        else:
            order = torch.arange(len(windows))
        steps = (torch.arange(input_length), torch.arange(output_length))
        count = len(windows)
        if self.config.drop_last if shuffle else self.config.drop_last_evaluation:
            count -= count % batch_size
            if count == 0 and not shuffle:
                raise ValueError(
                    f"drop_last leaves no batch: {len(windows)} windows < batch_size {batch_size}"
                )
        for start in range(0, count, batch_size):
            index = order[start : start + batch_size]
            if values.dim() == 3:
                batch_x = values[first[index]]
                batch_y = batch_x if output_length else second[index]
            else:
                batch_x = values[first[index, None] + steps[0]]
                batch_y = values[second[index, None] + steps[1]]
            yield batch_x, batch_y
