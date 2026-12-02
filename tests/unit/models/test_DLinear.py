from __future__ import annotations

import torch


def test_dlinear_heads_share_the_body_and_match_reference() -> None:
    from torch.nn import functional

    from kairots.models.DLinear import DLinear

    torch.manual_seed(0)
    batch_x = torch.randn(4, 96, 7)
    forecaster = DLinear(config=DLinear.Config(individual=True))
    assert forecaster(batch_x=batch_x).shape == (4, 24, 7)
    quantile = DLinear(config=DLinear.Config(head="Quantile", num_quantiles=5))
    assert quantile(batch_x=batch_x).shape == (4, 24, 7, 5)
    classifier = DLinear(config=DLinear.Config(head="Classification", num_classes=3))
    assert classifier(batch_x=batch_x).shape == (4, 3)
    assert classifier.body.linear_trend[0].out_features == 96

    # Reference: Time-Series-Library series_decomp + shared seasonal/trend linears.
    shared = DLinear(config=DLinear.Config())
    front = batch_x[:, :1, :].repeat(1, 12, 1)
    end = batch_x[:, -1:, :].repeat(1, 12, 1)
    padded = torch.cat([front, batch_x, end], dim=1).permute(0, 2, 1)
    trend = functional.avg_pool1d(padded, kernel_size=25, stride=1).permute(0, 2, 1)
    seasonal = batch_x - trend
    body = shared.body
    expected = body.linear_seasonal[0](seasonal.permute(0, 2, 1)) + (
        body.linear_trend[0](trend.permute(0, 2, 1))
    )
    torch.testing.assert_close(shared(batch_x=batch_x), expected.permute(0, 2, 1))
    # Native start; the official 1 / input_length uses Average body-weight patterns.
    weight = shared.state_dict()["body.linear_trend.0.weight"]
    assert not torch.equal(weight, torch.full((24, 96), 1 / 96))
