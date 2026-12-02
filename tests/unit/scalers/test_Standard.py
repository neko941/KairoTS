from __future__ import annotations

import torch


def test_standard_scaler_skips_unobserved_values() -> None:
    from kairots.scalers.Standard import Standard

    nan = float("nan")
    values = torch.tensor([[1.0, nan, nan], [3.0, 5.0, nan], [nan, 5.0, nan]])
    scaler = Standard.fit(values=values, config=Standard.Config(imputation="masked"))
    assert scaler.mean.tolist() == [2.0, 5.0, 0.0]
    assert scaler.scale.tolist() == [1.0, 1.0, 1.0]
