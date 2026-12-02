from __future__ import annotations

import torch


def test_jitter_adds_seeded_noise_of_scale_sigma() -> None:
    from kairots.augmentations.Jitter import Jitter

    jitter = Jitter(config=Jitter.Config(sigma=0.5))
    batch_x = torch.zeros(64, 32, 4)
    first = jitter.apply(batch_x=batch_x, generator=torch.Generator().manual_seed(1))
    again = jitter.apply(batch_x=batch_x, generator=torch.Generator().manual_seed(1))
    assert torch.equal(first, again)
    assert abs(first.std().item() - 0.5) < 0.02
