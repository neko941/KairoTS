"""STNet: channel layout, roads, and what each sensor's forecast may depend on."""

from typing import Any

import pytest
import torch

from kairots.models.STNet import STNet, return_probabilities


def _model(*, sensors: int = 4, features: int = 1, **options: Any) -> STNet:
    torch.manual_seed(0)
    model = STNet(
        config=STNet.Config(
            input_channels=sensors * features,
            output_channels=sensors * features,
            channel_names=tuple(
                f"{sensor}/{feature}"
                for sensor in range(sensors)
                for feature in range(features)
            ),
            hidden=8,
            **options,
        )
    )
    # A line of sensors: 0 - 1 - 2 - 3.
    line = torch.ones(sensors - 1, dtype=torch.bool).diag(1)
    model.roads = line | line.T
    model.walk = return_probabilities(roads=model.roads, steps=8)
    return model.eval()


def test_return_probabilities_of_a_line() -> None:
    line = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)
    chances = return_probabilities(roads=line, steps=3)
    assert chances.tolist() == [[0, 0.5, 0], [0, 1, 0], [0, 0.5, 0]]


def test_a_sensor_without_roads_never_returns() -> None:
    chances = return_probabilities(roads=torch.zeros(2, 2, dtype=torch.bool), steps=3)
    assert chances.tolist() == [[0, 0, 0], [0, 0, 0]]


def test_forecasts_do_not_depend_on_the_batch_in_the_paper_form() -> None:
    batch = torch.randn(5, 12, 4)
    model = _model()
    torch.testing.assert_close(model(batch_x=batch)[2:3], model(batch_x=batch[2:3]))
    model = _model(reference="code")
    assert not torch.allclose(model(batch_x=batch)[2:3], model(batch_x=batch[2:3]))


def test_only_neighbors_reach_the_graph_attention() -> None:
    model = _model()
    summary = torch.randn(1, 4, 8)
    moved = summary.clone()
    moved[:, 3] += 1
    before, after = (
        model.spatial(features=value, roads=model.roads, first_only=False)
        for value in (summary, moved)
    )
    changed = (before - after).abs().sum(-1)[0] > 1e-6
    assert changed.tolist() == [False, False, True, True]


def test_weights_fit_a_city_of_another_size() -> None:
    small, large = _model(sensors=3), _model(sensors=7)
    large.load_state_dict(small.state_dict())
    assert large(batch_x=torch.randn(2, 12, 7)).shape == (2, 6, 7)


def test_channels_keep_the_order_of_the_task() -> None:
    """Renaming the sensors' positions permutes the forecasts the same way."""
    model = _model(features=2)
    batch = torch.randn(2, 12, 8)
    # The task lists every sensor's first feature, then every second one.
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    other = STNet(
        config=STNet.Config(
            input_channels=8,
            output_channels=8,
            channel_names=tuple(f"{index // 2}/{index % 2}" for index in order),
            hidden=8,
        )
    ).eval()
    other.load_state_dict(model.state_dict())
    other.roads, other.walk = model.roads, model.walk
    torch.testing.assert_close(
        other(batch_x=batch[..., order]), model(batch_x=batch)[..., order]
    )


def test_covariates_and_calendar_reach_every_sensor() -> None:
    model = STNet(
        config=STNet.Config(
            input_channels=6,
            output_channels=3,
            calendar_channels=2,
            channel_names=(
                "0/speed",
                "1/speed",
                "2/speed",
                "0/flow",
                "1/flow",
                "2/flow",
            ),
        )
    ).eval()
    # The task adds horizon rows whose unknown values are NaN.
    batch = torch.randn(2, 18, 8)
    batch[:, 12:, :6] = torch.nan
    batch.requires_grad_()
    output = model(batch_x=batch)
    assert output.shape == (2, 6, 3)
    output.sum().backward()
    assert batch.grad is not None
    assert (batch.grad[:, :12].abs().sum((0, 1)) > 0).all()


@pytest.mark.parametrize(
    ("option", "part"),
    [
        ("use_pattern", None),
        ("use_structure", "structure"),
        ("use_hypernetwork", "hypernetwork"),
    ],
)
def test_ablations_drop_their_part(option: str, part: str | None) -> None:
    model = _model(**{option: False})
    assert model(batch_x=torch.randn(2, 12, 4)).shape == (2, 6, 4)
    if part is None:
        assert model.head.in_features == 2 * 6
    else:
        assert getattr(model, part) is None


def test_uneven_features_are_refused() -> None:
    with pytest.raises(ValueError, match="same features"):
        STNet(
            config=STNet.Config(
                input_channels=3, output_channels=3, channel_names=("0/a", "0/b", "1/a")
            )
        )
