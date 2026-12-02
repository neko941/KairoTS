from typing import Any

import pytest
import torch
from torch import Tensor, nn

from kairots.augmentations.CutMix import CutMix
from kairots.augmentations.EMixup import EMixup
from kairots.augmentations.Hflip import Hflip
from kairots.augmentations.Jitter import Jitter
from kairots.augmentations.MagnitudeWarp import MagnitudeWarp
from kairots.augmentations.Mixup import Mixup
from kairots.augmentations.Permutation import Permutation
from kairots.augmentations.Rotation import Rotation
from kairots.augmentations.Scaling import Scaling
from kairots.augmentations.TimeWarp import TimeWarp
from kairots.augmentations.Vflip import Vflip
from kairots.augmentations.WindowSlice import WindowSlice
from kairots.augmentations.WindowWarp import WindowWarp
from kairots.learners.Gradient import Gradient
from kairots.runtime.contracts import TrainingBatch


@pytest.mark.parametrize(
    "augmentation_type",
    (
        CutMix,
        EMixup,
        Hflip,
        Jitter,
        MagnitudeWarp,
        Mixup,
        Permutation,
        Rotation,
        Scaling,
        TimeWarp,
        Vflip,
        WindowSlice,
        WindowWarp,
    ),
)
def test_augmentations_keep_batch_shape(
    augmentation_type: type[Any],
) -> None:
    batch_x = torch.arange(48.0).reshape(3, 8, 2)
    batch_y = torch.arange(12.0).reshape(3, 2, 2)
    augmentation = augmentation_type(config=augmentation_type.Config())
    generator = torch.Generator().manual_seed(7)
    if hasattr(augmentation, "apply_batch"):
        result = augmentation.apply_batch(
            batch_x=batch_x, batch_y=batch_y, generator=generator
        )
        actual = result[0]
        assert result[1].shape == batch_y.shape
        assert result[2].shape == batch_y.shape
        assert 0 <= result[3] <= 1
    else:
        actual = augmentation.apply(batch_x=batch_x, generator=generator)
    assert actual.shape == batch_x.shape
    assert actual.isfinite().all()


def _mse(*, prediction: Tensor, target: Tensor) -> Tensor:
    return nn.functional.mse_loss(prediction, target)


def test_gradient_weights_both_mixed_targets() -> None:
    class _ScalarModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.value = nn.Parameter(torch.zeros(()))

        def forward(self, *, batch_x: Tensor) -> Tensor:
            return self.value.expand(batch_x.shape[0])

    model = _ScalarModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    learner = Gradient(config=Gradient.Config(fused_optimizer=False))
    batch = TrainingBatch(
        batch_x=torch.zeros(1, 2, 1),
        batch_y=torch.ones(1),
        target_b=torch.full((1,), 3.0),
        mixing=torch.tensor(0.25),
    )

    loss = learner.fit_epoch(
        model=model,
        optimizer=optimizer,
        batches=[batch],
        device=torch.device("cpu"),
        loss_function=_mse,
        regularizer=lambda: torch.zeros(()),
    )

    assert loss == pytest.approx(7.0)


def test_emixup_preserves_intentionally_missing_input_channels() -> None:
    batch_x = torch.randn(2, 8, 3)
    batch_x[:, :, 2] = torch.nan
    augmented, *_ = EMixup(config=EMixup.Config(vertical_flip_rate=1.0)).apply_batch(
        batch_x=batch_x,
        batch_y=torch.randn(2, 2, 1),
        generator=torch.Generator().manual_seed(3),
    )

    assert augmented[:, :, :2].isfinite().all()
    assert augmented[:, :, 2].isnan().all()
