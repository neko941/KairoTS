"""Narrow settings shared by update loops and gradient optimization clients."""

from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn

from kairots.optimizers.Adam import Adam
from kairots.runtime.contracts import TrainingBatch, TrainingExample
from kairots.runtime.device import move_tensor


def training_loss(
    *,
    model: nn.Module,
    prediction: Any,
    batch_x: Tensor,
    batch: TrainingExample,
    device: Any,
    loss_function: Any,
) -> Tensor:
    """The loss of one training batch, for every loop that trains a model.

    A model may supervise more than the horizon (`supervision`; FITS also backcasts).
    A mixing augmentation adds a second target.
    A model may add an auxiliary objective (`additional_loss`; DUET load balancing, CCM cluster loss)."""

    def scored(*, batch_y: Tensor) -> Tensor:
        target = move_tensor(tensor=batch_y, device=device, non_blocking=True)
        supervision: Any = getattr(model, "supervision", None)
        if supervision is not None:
            target = supervision(batch_x=batch_x, batch_y=target)
        return loss_function(prediction=prediction, target=target)

    loss = scored(batch_y=batch[1])
    if isinstance(batch, TrainingBatch):
        mixing = move_tensor(tensor=batch.mixing, device=device)
        loss = mixing * loss + (1 - mixing) * scored(batch_y=batch.target_b)
    additional: Any = getattr(model, "additional_loss", None)
    if additional is not None:
        loss = loss + additional
        setattr(model, "additional_loss", None)  # noqa: B010
    return loss


class Learner:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Learner"
        epochs: int = 1
        batches_per_epoch: int | None = None

        def __post_init__(self) -> None:
            if self.batches_per_epoch is not None and self.batches_per_epoch < 1:
                raise ValueError("learner.batches_per_epoch must be positive")


class Learning:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Learning"
        learning_rate: float = 0.0001
        optimizer: Any = field(default_factory=Adam.Config)
