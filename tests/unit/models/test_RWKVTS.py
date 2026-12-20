from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from fixtures.synthetic import ett_experiment, write_ett_sources

from kairots.config.schema import Experiment
from kairots.models.RWKVTS import RWKVTS, _TimeMixing


@pytest.mark.parametrize("reference", ["code", "paper"])
@pytest.mark.parametrize(
    ("input_length", "patch_length", "stride"),
    [(32, 8, 4), (1024, 16, 8)],
)
def test_rwkvts_forward_shapes_and_gradients(
    reference: Literal["code", "paper"],
    input_length: int,
    patch_length: int,
    stride: int,
) -> None:
    torch.manual_seed(5)
    model = RWKVTS(
        config=RWKVTS.Config(
            input_length=input_length,
            output_length=12,
            input_channels=3,
            d_model=16,
            heads=2,
            encoder_layers=2,
            patch_length=patch_length,
            stride=stride,
            dropout=0.1,
            reference=reference,
        )
    )
    output = model(batch_x=torch.randn(2, input_length, 3))
    assert output.shape == (2, 12, 3)
    loss = output.square().mean()
    loss.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


@pytest.mark.parametrize("steps", [13, 128])
def test_rwkvts_chunked_and_recurrent_wkv_agree_for_per_head_parameters(
    steps: int,
) -> None:
    torch.manual_seed(11)
    code_cfg = RWKVTS.Config(
        input_length=32,
        output_length=8,
        input_channels=2,
        d_model=16,
        heads=2,
        encoder_layers=2,
        patch_length=8,
        stride=4,
        reference="code",
    )
    paper_cfg = RWKVTS.Config(
        input_length=32,
        output_length=8,
        input_channels=2,
        d_model=16,
        heads=2,
        encoder_layers=2,
        patch_length=8,
        stride=4,
        reference="paper",
    )
    code_mix = _TimeMixing(config=code_cfg, layer_index=0)
    paper_mix = _TimeMixing(config=paper_cfg, layer_index=0)
    with torch.no_grad():
        code_decay = torch.tensor([[-3.2], [-2.1]])
        code_first = torch.tensor([[0.4], [-0.3]])
        code_mix.time_decay.copy_(code_decay)
        code_mix.time_first.copy_(code_first)
        paper_mix.time_decay.copy_(code_decay.expand(2, 8))
        paper_mix.time_first.copy_(code_first.expand(2, 8))

    receptance = torch.randn(2, 2, steps, 8)
    key = torch.randn(2, 2, steps, 8)
    value = torch.randn(2, 2, steps, 8)
    with torch.no_grad():
        chunked = code_mix._chunked_wkv(
            receptance=receptance,
            key=key.transpose(-2, -1),
            value=value,
            steps=steps,
        )
        recurrent = paper_mix._recurrent_wkv(
            receptance=receptance,
            key=key,
            value=value,
        )
    torch.testing.assert_close(chunked, recurrent, atol=1e-5, rtol=1e-5)


def test_rwkvts_channel_independence_and_head_prefix() -> None:
    torch.manual_seed(19)
    model = RWKVTS(
        config=RWKVTS.Config(
            input_length=32,
            output_length=8,
            input_channels=3,
            d_model=16,
            heads=2,
            encoder_layers=2,
            patch_length=8,
            stride=4,
            dropout=0.0,
        )
    )
    model.eval()
    batch_x = torch.randn(2, 32, 3)
    perturbed = batch_x.clone()
    perturbed[:, :, 2] += 4.0

    with torch.no_grad():
        base_out = model(batch_x=batch_x)
        perturbed_out = model(batch_x=perturbed)

    torch.testing.assert_close(base_out[:, :, 0], perturbed_out[:, :, 0])
    torch.testing.assert_close(base_out[:, :, 1], perturbed_out[:, :, 1])
    assert not torch.allclose(base_out[:, :, 2], perturbed_out[:, :, 2])

    names = [name for name, _ in model.named_parameters()]
    assert [name for name in names if name.startswith("head.")] == [
        "head.projection.weight",
        "head.projection.bias",
    ]


def test_rwkvts_rejects_invalid_config_and_shapes() -> None:
    with pytest.raises(ValueError, match="encoder_layers must be >= 2"):
        RWKVTS.Config(encoder_layers=1)
    with pytest.raises(ValueError, match="heads must be >= 2"):
        RWKVTS.Config(heads=1)
    with pytest.raises(ValueError, match="heads"):
        RWKVTS.Config(d_model=15, heads=2)
    with pytest.raises(ValueError, match="patch_length"):
        RWKVTS.Config(input_length=8, patch_length=16)
    with pytest.raises(ValueError, match="dropout"):
        RWKVTS.Config(dropout=1.0)
    with pytest.raises(ValueError, match="reference"):
        RWKVTS.Config(reference="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="head must be one of"):
        RWKVTS(config=RWKVTS.Config(head="Classification"))

    model = RWKVTS(
        config=RWKVTS.Config(
            input_length=32,
            output_length=8,
            input_channels=3,
            d_model=16,
            heads=2,
            encoder_layers=2,
            patch_length=8,
            stride=4,
        )
    )
    with pytest.raises(ValueError, match="expects"):
        model(batch_x=torch.randn(2, 32, 4))


def test_rwkvts_resolves_in_forecasting_and_rejects_classification(
    workspace_tmp_path: Path,
) -> None:
    from integration.tasks.test_Classification import _config, _raw

    raw = workspace_tmp_path / "raw"
    write_ett_sources(path=raw)
    forecast = ett_experiment(
        raw_path=raw, runs_dir=workspace_tmp_path / "forecast"
    ).to_dict()
    forecast["model"] = {
        "name": "RWKVTS",
        "d_model": 16,
        "heads": 2,
        "encoder_layers": 2,
        "patch_length": 4,
        "stride": 2,
    }
    resolved = Experiment.from_dict(values=forecast)
    assert resolved.model.name == "RWKVTS"
    assert resolved.model.head == "Forecasting"

    class_raw = _raw(root=workspace_tmp_path / "class_raw")
    classification: dict[str, Any] = _config(
        root=workspace_tmp_path / "classification", raw=class_raw, iterations=1
    )
    classification["model"] = {
        "name": "RWKVTS",
        "d_model": 16,
        "heads": 2,
        "encoder_layers": 2,
        "patch_length": 4,
        "stride": 2,
    }
    with pytest.raises(ValueError):
        Experiment.from_dict(values=classification)
