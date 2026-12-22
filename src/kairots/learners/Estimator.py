"""Native fit supports estimators with their own training, such as XGBoost.

It uses no optimizer.
Each epoch is one `model.fit` call on every training window, or one `model.fit_batches` call on the batches.
`chronological` keeps the windows in time order, for estimators that cross-validate in time."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from kairots.learners.base import Learner


@dataclass(kw_only=True)
class Estimator:
    GROUP = "Native fit"
    # Runs under runtime.device="multi_cuda".
    MULTI_CUDA = True

    @dataclass(kw_only=True)
    class Config(Learner.Config):
        name: str = "Estimator"
        chronological: bool = False

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def optimizer(self, *, model: nn.Module) -> None:
        return None

    def fit_epoch(
        self,
        *,
        model: Any,
        optimizer: Any,
        batches: list[tuple[Tensor, Tensor]],
        device: torch.device,
        loss_function: Any,
        regularizer: Any,
    ) -> float:
        """Fit on all windows without the gradient learner's update machinery.

        An estimator owns its objective, so `loss_function` and `regularizer` do not define its training loss.
        A model with `fit_batches` reads the batches itself, so the windows are never stacked."""
        fit_batches = getattr(model, "fit_batches", None)
        if fit_batches is not None:
            return fit_batches(batches=batches)
        contexts, futures = [], []
        for batch_x, batch_y in batches:
            contexts.append(batch_x.cpu())
            futures.append(batch_y.cpu())
        return model.fit(batch_x=torch.cat(contexts), batch_y=torch.cat(futures))
