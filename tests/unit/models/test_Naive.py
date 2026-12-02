from __future__ import annotations

import torch


def test_naive_repeats_the_last_observed_step() -> None:
    from kairots.models.Naive import Naive

    batch_x = torch.arange(24.0).reshape(2, 4, 3)
    forecast = Naive(config=Naive.Config(output_length=5))(batch_x=batch_x)
    assert forecast.shape == (2, 5, 3)
    assert torch.equal(forecast, batch_x[:, -1:, :].repeat(1, 5, 1))
    assert not list(Naive(config=Naive.Config()).parameters())
