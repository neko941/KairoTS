from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from fixtures.synthetic import ett_experiment, write_ett_sources
from torch import nn

from kairots.config.schema import Experiment
from kairots.models.GRU import GRU
from kairots.models.LSTM import LSTM
from kairots.models.RNN import RNN

_MODELS: list[tuple[type[Any], Any]] = [
    (RNN, nn.RNN),
    (LSTM, nn.LSTM),
    (GRU, nn.GRU),
]


def _reference_forecast(
    *,
    cell_type: Any,
    model: RNN | LSTM | GRU,
    batch_x: torch.Tensor,
    **extra: Any,
) -> torch.Tensor:
    config = model.config
    reference_cell = cell_type(
        config.input_channels,
        config.hidden,
        num_layers=config.recurrent_layers,
        batch_first=True,
        dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
        bidirectional=config.bidirectional,
        **extra,
    )
    width = config.hidden * (2 if config.bidirectional else 1)
    reference_head = nn.Linear(width, config.output_length * config.output_channels)
    reference_cell.load_state_dict(model.recurrent.state_dict())
    reference_head.load_state_dict(model.head.projection.state_dict())  # type: ignore[union-attr]
    reference_cell.eval()
    reference_head.eval()
    with torch.no_grad():
        _, state = reference_cell(batch_x)
        hidden = state[0] if isinstance(state, tuple) else state
        features = (
            torch.cat((hidden[-2], hidden[-1]), dim=-1)
            if config.bidirectional
            else hidden[-1]
        )
        return reference_head(features).view(
            batch_x.shape[0], config.output_length, config.output_channels
        )


def _reference_classification(
    *,
    cell_type: Any,
    model: RNN | LSTM | GRU,
    batch_x: torch.Tensor,
) -> torch.Tensor:
    config = model.config
    reference_cell = cell_type(
        config.input_channels,
        config.hidden,
        num_layers=config.recurrent_layers,
        batch_first=True,
        dropout=config.dropout if config.recurrent_layers > 1 else 0.0,
        bidirectional=config.bidirectional,
    )
    width = config.hidden * (2 if config.bidirectional else 1)
    reference_head = nn.Linear(width, config.num_classes)
    reference_cell.load_state_dict(model.recurrent.state_dict())
    reference_head.load_state_dict(model.head.projection.state_dict())  # type: ignore[union-attr]
    reference_cell.eval()
    reference_head.eval()
    with torch.no_grad():
        _, state = reference_cell(batch_x)
        hidden = state[0] if isinstance(state, tuple) else state
        features = (
            torch.cat((hidden[-2], hidden[-1]), dim=-1)
            if config.bidirectional
            else hidden[-1]
        )
        return reference_head(features)


@pytest.mark.parametrize(("model_type", "cell_type"), _MODELS)
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("recurrent_layers", [1, 2])
def test_recurrent_forecasting_matches_pytorch_reference(
    model_type: type[Any],
    cell_type: type[nn.RNNBase],
    bidirectional: bool,
    recurrent_layers: int,
) -> None:
    torch.manual_seed(0)
    config = model_type.Config(
        input_length=12,
        output_length=4,
        input_channels=5,
        output_channels=3,
        hidden=8,
        recurrent_layers=recurrent_layers,
        bidirectional=bidirectional,
        dropout=0.2,
    )
    model = model_type(config=config).eval()
    batch_x = torch.randn(3, 12, 5)
    got = model(batch_x=batch_x)
    expected = _reference_forecast(cell_type=cell_type, model=model, batch_x=batch_x)
    assert got.shape == (3, 4, 3)
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(("model_type", "cell_type"), _MODELS)
@pytest.mark.parametrize("bidirectional", [False, True])
def test_recurrent_classification_matches_pytorch_reference(
    model_type: type[Any],
    cell_type: type[nn.RNNBase],
    bidirectional: bool,
) -> None:
    torch.manual_seed(1)
    config = model_type.Config(
        head="Classification",
        input_length=10,
        output_length=0,
        input_channels=4,
        output_channels=0,
        hidden=6,
        recurrent_layers=2,
        bidirectional=bidirectional,
        num_classes=5,
    )
    model = model_type(config=config).eval()
    batch_x = torch.randn(2, 10, 4)
    got = model(batch_x=batch_x)
    expected = _reference_classification(
        cell_type=cell_type, model=model, batch_x=batch_x
    )
    assert got.shape == (2, 5)
    torch.testing.assert_close(got, expected)


def test_rnn_relu_nonlinearity_matches_pytorch() -> None:
    torch.manual_seed(2)
    config = RNN.Config(
        input_length=8,
        output_length=3,
        input_channels=2,
        output_channels=2,
        hidden=6,
        recurrent_layers=2,
        nonlinearity="relu",
    )
    model = RNN(config=config).eval()
    batch_x = torch.randn(2, 8, 2)
    got = model(batch_x=batch_x)
    expected = _reference_forecast(
        cell_type=nn.RNN, model=model, batch_x=batch_x, nonlinearity="relu"
    )
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(("model_type", "_"), _MODELS)
def test_single_layer_dropout_omits_rnn_warning_and_gates_train_only(
    model_type: type[Any], _: type[nn.RNNBase]
) -> None:
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model = model_type(
            config=model_type.Config(
                input_length=8,
                output_length=2,
                input_channels=3,
                output_channels=3,
                hidden=8,
                recurrent_layers=1,
                dropout=0.5,
            )
        )
    assert not recorded
    batch_x = torch.randn(4, 8, 3)
    model.eval()
    first = model(batch_x=batch_x)
    second = model(batch_x=batch_x)
    torch.testing.assert_close(first, second)

    model.train()
    torch.manual_seed(10)
    train_a = model(batch_x=batch_x)
    torch.manual_seed(11)
    train_b = model(batch_x=batch_x)
    assert not torch.allclose(train_a, train_b)


@pytest.mark.parametrize(("model_type", "_"), _MODELS)
def test_recurrent_separates_head_prefix_and_backpropagates(
    model_type: type[Any], _: type[nn.RNNBase]
) -> None:
    model = model_type(
        config=model_type.Config(
            input_length=6,
            output_length=2,
            input_channels=3,
            output_channels=3,
            hidden=4,
            recurrent_layers=1,
        )
    )
    names = [name for name, _ in model.named_parameters()]
    assert any(name.startswith("recurrent.") for name in names)
    assert [name for name in names if name.startswith("head.")] == [
        "head.projection.weight",
        "head.projection.bias",
    ]
    loss = model(batch_x=torch.randn(2, 6, 3)).square().mean()
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize(("model_type", "_"), _MODELS)
def test_recurrent_rejects_invalid_config_and_shapes(
    model_type: type[Any], _: type[nn.RNNBase]
) -> None:
    with pytest.raises(ValueError, match="hidden must be >= 1"):
        model_type.Config(hidden=0)
    with pytest.raises(ValueError, match="recurrent_layers must be >= 1"):
        model_type.Config(recurrent_layers=0)
    with pytest.raises(ValueError, match="dropout"):
        model_type.Config(dropout=1.0)
    with pytest.raises(ValueError, match="output_channels"):
        model_type.Config(input_channels=3, output_channels=4)
    with pytest.raises(ValueError, match="classes"):
        model_type.Config(head="Classification", num_classes=1)
    with pytest.raises(ValueError, match="head must be one of"):
        model_type(config=model_type.Config(head="Imputation"))

    model = model_type(
        config=model_type.Config(
            input_length=6, output_length=2, input_channels=3, output_channels=3
        )
    )
    with pytest.raises(ValueError, match="inputs"):
        model(batch_x=torch.randn(2, 6, 4))


def test_rnn_rejects_invalid_nonlinearity() -> None:
    with pytest.raises(ValueError, match="nonlinearity"):
        RNN.Config(nonlinearity="gelu")  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["RNN", "LSTM", "GRU"])
def test_recurrent_resolves_in_forecasting_and_classification_experiments(
    workspace_tmp_path: Path, name: str
) -> None:
    from integration.tasks.test_Classification import _config, _raw

    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    forecast = ett_experiment(
        raw_path=raw, runs_dir=workspace_tmp_path / "forecast"
    ).to_dict()
    forecast["model"] = {"name": name, "hidden": 16, "recurrent_layers": 2}
    resolved_forecast = Experiment.from_dict(values=forecast)
    assert resolved_forecast.model.name == name
    assert resolved_forecast.model.head == "Forecasting"

    class_raw = _raw(root=workspace_tmp_path / "class_raw")
    classification = _config(
        root=workspace_tmp_path / "classification", raw=class_raw, iterations=1
    )
    classification["model"] = {"name": name, "hidden": 16, "recurrent_layers": 2}
    resolved_classification = Experiment.from_dict(values=classification)
    assert resolved_classification.model.name == name
    assert resolved_classification.model.head == "Classification"
