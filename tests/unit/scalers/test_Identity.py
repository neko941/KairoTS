from __future__ import annotations

import torch

from kairots.scalers.Identity import Identity


def test_identity_scaler_returns_values_unchanged() -> None:
    values = torch.tensor([[1.0, 4.0], [3.0, 4.0]])
    scaler = Identity.fit(values=values, config=Identity.Config())
    assert scaler.mean.tolist() == [0.0, 0.0]
    assert scaler.scale.tolist() == [1.0, 1.0]
