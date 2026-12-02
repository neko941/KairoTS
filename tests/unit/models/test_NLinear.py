from __future__ import annotations

import torch


def test_nlinear_subtracts_and_restores_the_last_history_step() -> None:
    from kairots.models.NLinear import NLinear

    torch.manual_seed(0)
    batch_x = torch.randn(4, 96, 7, requires_grad=True)
    model = NLinear(config=NLinear.Config())
    forecast = model(batch_x=batch_x)
    assert forecast.shape == (4, 24, 7)
    last = batch_x[:, -1:, :].detach()
    expected = (
        model.temporal.linears[0]((batch_x - last).transpose(1, 2)).transpose(1, 2)
        + last
    )
    torch.testing.assert_close(forecast, expected)
    # The normalization cancels a constant shift of the whole history window.
    shift = torch.randn(4, 1, 7)
    shifted = model(batch_x=batch_x.detach() + shift)
    torch.testing.assert_close(shifted, forecast.detach() + shift)

    individual = NLinear(config=NLinear.Config(individual=True))
    assert individual(batch_x=batch_x).shape == (4, 24, 7)
