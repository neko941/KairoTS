from __future__ import annotations

import torch


def test_linear_individual_maps_each_variate() -> None:
    from kairots.models.Linear import Linear

    torch.manual_seed(0)
    batch_x = torch.randn(4, 96, 7)
    shared = Linear(config=Linear.Config())
    individual = Linear(config=Linear.Config(individual=True))
    linears = individual.temporal.linears
    assert shared(batch_x=batch_x).shape == (4, 24, 7)
    assert individual(batch_x=batch_x).shape == (4, 24, 7)
    expected = torch.stack(
        [linears[channel](batch_x[:, :, channel]) for channel in range(7)],
        dim=2,
    )
    torch.testing.assert_close(individual(batch_x=batch_x), expected)


def test_linear_classification_head_reads_the_mapped_window() -> None:
    from kairots.models.Linear import Linear

    torch.manual_seed(0)
    batch_x = torch.randn(4, 96, 7)
    model = Linear(config=Linear.Config(head="Classification", num_classes=3))
    assert model(batch_x=batch_x).shape == (4, 3)
    expected = model.head.projection(
        model.temporal(batch_x=batch_x).flatten(start_dim=1)
    )
    torch.testing.assert_close(model(batch_x=batch_x), expected)
    assert {name.split(".")[0] for name, _ in model.named_parameters()} == {
        "temporal",
        "head",
    }
