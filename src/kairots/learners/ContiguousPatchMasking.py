"""Fit a patch model on the patch after every token while runs of whole input patches are missing.

Title: TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning
Authors: Auer et al.
Venue: Conference on Neural Information Processing Systems, 2025
DOI: none
Preprint: arXiv:2505.23719v2
Code: none
ID: 635
Family: Learner
Tasks: Forecasting

The history and the horizon form one series, and the loss covers every patch but the first.
Each series draws a run length c from 1 to `maximum_run` patches and a probability p from 0 to `maximum_probability`.
Every whole run of c patches is then missing from the input with probability p, and the targets stay complete.
Patches left over at the end, when c does not divide the series, stay visible; the paper does not say where they go.
`maximum_run` 0 masks nothing, which is plain next-patch training (paper Table 3).
`mask_horizon` also hides the targets' horizon from the input: the paper's naive multi-patch training, and the TiRex-2 training layout.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Annotated, Any

import torch
from torch import Tensor

from kairots.layers.NextPatchForecaster import pad_to_patches
from kairots.learners.Gradient import Gradient
from kairots.limits import Range, check
from kairots.runtime.contracts import TrainingBatch, TrainingExample


class ContiguousPatchMasking(Gradient):
    GROUP = "Gradient"
    REQUIRES = {"model.name": ("TiRex", "TiRex2")}

    @dataclass(kw_only=True)
    class Config(Gradient.Config):
        name: str = "ContiguousPatchMasking"
        maximum_run: Annotated[int, Range(low=0)] = 5
        maximum_probability: Annotated[float, Range(low=0.0, high=1.0)] = 0.25
        mask_horizon: bool = False

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config, parallel: bool = False) -> None:
        super().__init__(config=config, parallel=parallel)
        self.config: ContiguousPatchMasking.Config = config

    def fit_epoch(
        self,
        *,
        model: Any,
        optimizer: torch.optim.Optimizer,
        batches: Iterable[TrainingExample],
        device: torch.device,
        loss_function: Any,
        regularizer: Any,
    ) -> float:
        return super().fit_epoch(
            model=model,
            optimizer=optimizer,
            batches=self._series(model=model, batches=batches),
            device=device,
            loss_function=loss_function,
            regularizer=regularizer,
        )

    def _series(
        self, *, model: Any, batches: Iterable[TrainingExample]
    ) -> Iterator[TrainingExample]:
        patch_length = model.config.patch_length
        for batch in batches:
            batch_x, batch_y = batch
            history = model.config.input_length
            series = whole_series(batch_x=batch_x, batch_y=batch_y, history=history)
            visible = series.clone()
            outputs = batch_y.shape[2]
            if self.config.mask_horizon:
                visible[:, -batch_y.shape[1] :, :outputs] = torch.nan
            if self.config.maximum_run:
                visible[self._mask(series=series, patch_length=patch_length)] = (
                    torch.nan
                )
            target = _targets(series=series[..., :outputs], patch_length=patch_length)
            if isinstance(batch, TrainingBatch):
                other = whole_series(
                    batch_x=batch_x, batch_y=batch.target_b, history=history
                )
                yield TrainingBatch(
                    batch_x=visible,
                    batch_y=target,
                    target_b=_targets(
                        series=other[..., :outputs], patch_length=patch_length
                    ),
                    mixing=batch.mixing,
                )
            else:
                yield visible, target

    def _mask(self, *, series: Tensor, patch_length: int) -> Tensor:
        batch, steps, channels = series.shape
        patches = -(-steps // patch_length)
        run = torch.randint(1, self.config.maximum_run + 1, (batch, 1, channels))
        probability = self.config.maximum_probability * torch.rand(batch, 1, channels)
        index = torch.arange(patches).view(1, -1, 1) // run
        draws = torch.rand(batch, patches, channels).gather(1, index)
        masked = (draws < probability) & (index < patches // run)
        steps_masked = masked.repeat_interleave(patch_length, dim=1)[:, -steps:]
        return steps_masked.to(series.device)


def whole_series(*, batch_x: Tensor, batch_y: Tensor, history: int) -> Tensor:
    """History then horizon of every channel; a covariate input already has the horizon rows."""
    steps, outputs = batch_y.shape[1:]
    if batch_x.shape[1] > history:
        series = batch_x.clone()
        series[:, -steps:, :outputs] = batch_y
        return series
    return torch.cat([batch_x, batch_y], dim=1)


def _targets(*, series: Tensor, patch_length: int) -> Tensor:
    return pad_to_patches(series=series, patch_length=patch_length)[:, patch_length:]
