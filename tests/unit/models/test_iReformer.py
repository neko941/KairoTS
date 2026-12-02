from __future__ import annotations

import torch


def test_ireformer_pads_variates_to_lsh_bucket_length() -> None:
    from kairots.models.iReformer import iReformer

    model = iReformer(
        config=iReformer.Config(
            input_length=12,
            output_length=5,
            input_channels=3,
            output_channels=2,
            calendar_channels=4,
            d_model=8,
            d_ff=16,
            encoder_layers=1,
            attention_heads=2,
            dropout=0,
        )
    )
    batch_x = torch.randn(2, 17, 7, requires_grad=True)
    forecast = model(batch_x=batch_x)
    assert forecast.shape == (2, 5, 2)
    assert torch.isfinite(forecast).all()
    forecast.mean().backward()
    assert batch_x.grad is not None
    assert torch.isfinite(batch_x.grad).all()
