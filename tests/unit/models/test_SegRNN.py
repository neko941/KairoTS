from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.models.SegRNN import SegRNN


@pytest.mark.parametrize("cell", ["gru", "lstm", "rnn"])
@pytest.mark.parametrize("decoding", ["pmf", "rmf"])
@pytest.mark.parametrize("channel_embedding", [True, False])
@pytest.mark.parametrize("revin", [False, True])
def test_segrnn_variants_forward_shape_and_gradients(
    cell: Literal["gru", "lstm", "rnn"],
    decoding: Literal["pmf", "rmf"],
    channel_embedding: bool,
    revin: bool,
) -> None:
    torch.manual_seed(7)
    model = SegRNN(
        config=SegRNN.Config(
            input_length=12,
            output_length=8,
            input_channels=3,
            d_model=8,
            segment_length=4,
            dropout=0.1,
            cell=cell,
            decoding=decoding,
            channel_embedding=channel_embedding,
            revin=revin,
        )
    )
    batch_x = torch.randn(2, 12, 3)
    output = model(batch_x=batch_x)
    assert output.shape == (2, 8, 3)
    loss = output.square().mean()
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_segrnn_channel_independence_and_shared_rnn_parameters() -> None:
    torch.manual_seed(3)
    model = SegRNN(
        config=SegRNN.Config(
            input_length=12,
            output_length=8,
            input_channels=3,
            d_model=8,
            segment_length=4,
            dropout=0.0,
            channel_embedding=False,
            revin=False,
        )
    )
    model.eval()
    batch_x = torch.randn(2, 12, 3)
    perturbed = batch_x.clone()
    perturbed[:, :, 1] += 5.0

    with torch.no_grad():
        base_out = model(batch_x=batch_x)
        perturbed_out = model(batch_x=perturbed)

    torch.testing.assert_close(base_out[:, :, 0], perturbed_out[:, :, 0])
    torch.testing.assert_close(base_out[:, :, 2], perturbed_out[:, :, 2])
    assert not torch.allclose(base_out[:, :, 1], perturbed_out[:, :, 1])

    names = [name for name, _ in model.named_parameters()]
    assert any(name.startswith("recurrent.") for name in names)
    assert [name for name in names if name.startswith("head.")] == [
        "head.projection.weight",
        "head.projection.bias",
    ]


def test_segrnn_rejects_invalid_config_and_shapes() -> None:
    with pytest.raises(ValueError, match="d_model must be >= 1"):
        SegRNN.Config(d_model=0)
    with pytest.raises(ValueError, match="input_length"):
        SegRNN.Config(input_length=10, output_length=8, segment_length=4)
    with pytest.raises(ValueError, match="output_length"):
        SegRNN.Config(input_length=12, output_length=10, segment_length=4)
    with pytest.raises(ValueError, match="even d_model"):
        SegRNN.Config(d_model=9, decoding="pmf", channel_embedding=True)
    with pytest.raises(ValueError, match="dropout"):
        SegRNN.Config(dropout=1.0)
    with pytest.raises(ValueError, match="cell"):
        SegRNN.Config(cell="tcn")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decoding"):
        SegRNN.Config(decoding="direct")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head must be one of"):
        SegRNN(config=SegRNN.Config(head="Classification"))

    model = SegRNN(
        config=SegRNN.Config(
            input_length=12,
            output_length=8,
            input_channels=3,
            d_model=8,
            segment_length=4,
        )
    )
    with pytest.raises(ValueError, match="expects"):
        model(batch_x=torch.randn(2, 12, 4))


def test_segrnn_resolves_in_forecasting_and_rejects_classification(
    workspace_tmp_path: Path,
) -> None:
    from integration.tasks.test_Classification import _config, _raw

    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    forecast = ett_experiment(
        raw_path=raw, runs_dir=workspace_tmp_path / "forecast"
    ).to_dict()
    forecast["model"] = {
        "name": "SegRNN",
        "d_model": 16,
        "segment_length": 1,
    }
    resolved = Experiment.from_dict(values=forecast)
    assert resolved.model.name == "SegRNN"
    assert resolved.model.head == "Forecasting"

    class_raw = _raw(root=workspace_tmp_path / "class_raw")
    classification = _config(
        root=workspace_tmp_path / "classification", raw=class_raw, iterations=1
    )
    classification["model"] = {"name": "SegRNN", "d_model": 16, "segment_length": 1}
    with pytest.raises(ValueError):
        Experiment.from_dict(values=classification)
