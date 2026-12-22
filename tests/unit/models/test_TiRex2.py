from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from kairots.models.TiRex2 import TiRex2, has_trend


def _model(**fields: Any) -> TiRex2:
    values: dict[str, Any] = dict(
        input_length=32,
        output_length=12,
        output_channels=2,
        num_quantiles=9,
        patch_length=8,
        d_model=16,
        d_ff=32,
        encoder_layers=2,
        heads=2,
        mlstm_at=(0,),
    )
    torch.manual_seed(0)
    return TiRex2(config=TiRex2.Config(**{**values, **fields}))


def _covariate_batch() -> Tensor:
    """Two targets, one past covariate and one known covariate."""
    batch_x = torch.randn(3, 44, 4)
    batch_x[:, 32:, :3] = torch.nan
    return batch_x


def test_tirex2_reads_both_kinds_of_covariates() -> None:
    model = _model().eval()
    batch_x = _covariate_batch()
    with torch.no_grad():
        levels = model(batch_x=batch_x)
        assert levels.shape == (3, 12, 2, 9)
        assert (levels.diff(dim=-1) >= 0).all()
        for step, channel in ((10, 2), (40, 3)):
            changed = batch_x.clone()
            changed[:, step, channel] += 3.0
            assert not torch.equal(model(batch_x=changed), levels)
        permuted = model(batch_x=batch_x[:, :, [1, 0, 2, 3]])
    torch.testing.assert_close(permuted[:, :, [1, 0]], levels, atol=1e-4, rtol=1e-4)


def test_tirex2_reads_known_covariates_up_to_the_last_step() -> None:
    model = _model().eval()
    batch_x = _covariate_batch()
    # A 0/1 covariate is not scaled, so only the backward pass can carry its last step.
    batch_x[:, :, 3] = (batch_x[:, :, 3] > 0).to(batch_x.dtype)
    changed = batch_x.clone()
    changed[:, -1, 3] = 1.0 - changed[:, -1, 3]
    with torch.no_grad():
        assert not torch.equal(model(batch_x=changed), model(batch_x=batch_x))


def test_tirex2_never_leaks_a_target_into_a_covariate() -> None:
    model = _model().eval()
    batch_x = _covariate_batch()
    changed = batch_x.clone()
    changed[:, :32, :2] += torch.randn(3, 32, 2)
    seen: list[Tensor] = []
    model.encoder_norm.register_forward_pre_hook(
        lambda module, arguments: seen.append(arguments[0].unflatten(0, (3, 4)))
    )
    with torch.no_grad():
        model(batch_x=batch_x)
        model(batch_x=changed)
    torch.testing.assert_close(seen[0][:, 2:], seen[1][:, 2:], atol=1e-6, rtol=0)
    assert not torch.allclose(seen[0][:, :2], seen[1][:, :2])


def test_tirex2_scaler_inverts_and_passes_binary_rows() -> None:
    model = _model()
    rows = torch.stack([torch.randn(40) * 50 + 9, (torch.randn(40) > 0).float()])
    scaled = model.scale(rows=rows)
    assert torch.equal(scaled[1], rows[1])
    restored = model.unscale(rows=scaled.unsqueeze(1))[:, 0]
    torch.testing.assert_close(restored, rows, atol=1e-3, rtol=1e-4)


def test_tirex2_lone_series_skips_the_variate_mixer() -> None:
    model = _model(output_channels=1).eval()
    for mixer in model.variate_encoder:
        mixer.register_forward_pre_hook(lambda *_: pytest.fail("mixer ran"))
    with torch.no_grad():
        assert model(batch_x=torch.randn(2, 32, 1)).shape == (2, 12, 1, 9)


def test_tirex2_sign_flip_makes_the_forecast_odd() -> None:
    model = _model(sign_flip=True).eval()
    batch_x = torch.randn(2, 32, 2)
    with torch.no_grad():
        levels, mirrored = model(batch_x=batch_x), model(batch_x=-batch_x)
    torch.testing.assert_close(mirrored, -levels.flip(-1), atol=1e-5, rtol=1e-4)


def test_tirex2_trend_postprocess_continues_a_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line = 5 + 2 * torch.arange(32.0)
    history = torch.stack([line, torch.randn(32)], dim=1).unsqueeze(0)
    assert has_trend(history=history).flatten().tolist() == [True, False]
    model = _model(postprocess="trend").eval()
    seen: list[Tensor] = []

    def steps_of_two(*, series: Tensor) -> Tensor:
        seen.append(series)
        return torch.full((1, series.shape[1] - 8, 2, 9), 2.0)

    monkeypatch.setattr(model, "next_patches", steps_of_two)
    levels = model(batch_x=history)
    assert seen[0][0, :3, 0].tolist() == [0.0, 2.0, 2.0]
    torch.testing.assert_close(levels[0, :, 0, 4], 67 + 2 * torch.arange(1.0, 13.0))
    assert (levels[0, :, 1] == 2.0).all()


_PROJECTION = {"expand": "hidden_layer", "contract": "output_layer"}
_PROJECTION["shortcut"] = "residual_layer"


def _official_state(*, model: TiRex2) -> dict[str, Tensor]:
    """The model's weights under the names and shapes of the official checkpoint (block 0 mLSTM, block 1 sLSTM)."""
    ours = model.state_dict()
    state = {"stack_out_norm.weight": ours["encoder_norm.weight"]}
    for name, official in (
        ("patch_embedding", "input_patch_embedding"),
        ("head", "output_patch_embedding"),
    ):
        for layer, official_layer in _PROJECTION.items():
            for kind in ("weight", "bias"):
                key = f"{official}.{official_layer}.{kind}"
                state[key] = ours[f"{name}.{layer}.{kind}"]
    for index in range(2):
        time, variate = f"stack.{index}.time_mixer.", f"stack.{index}.variate_mixer."
        block, mixer = f"encoder.{index}.", f"variate_encoder.{index}."
        names = {
            f"{time}norm_lstm.weight": f"{block}xlstm_norm.weight",
            f"{time}norm_ffn.weight": f"{block}feedforward_norm.weight",
            f"{time}combination.weight": f"{block}merge.weight",
            f"{time}ffn.proj_up_gate.weight": f"{block}feedforward.gate.weight",
            f"{time}ffn.proj_up.weight": f"{block}feedforward.expand.weight",
            f"{time}ffn.proj_down.weight": f"{block}feedforward.contract.weight",
            f"{variate}norm_attn.weight": f"{mixer}attention_norm.weight",
            f"{variate}norm_ffn.weight": f"{mixer}feedforward_norm.weight",
            f"{variate}attn.WQ.weight": f"{mixer}query.weight",
            f"{variate}attn.WK.weight": f"{mixer}key.weight",
            f"{variate}attn.WV.weight": f"{mixer}value.weight",
            f"{variate}attn.WO.weight": f"{mixer}output.weight",
            f"{variate}ffn.wi.weight": f"{mixer}expand.weight",
            f"{variate}ffn.wo.weight": f"{mixer}contract.weight",
        }
        state |= {official: ours[name] for official, name in names.items()}
    cell = "stack.0.time_mixer.fwd_cell."
    state |= {
        f"{cell}in_proj.weight": ours["encoder.0.xlstm.projection.weight"],
        f"{cell}in_proj.bias": ours["encoder.0.xlstm.projection.bias"],
        f"{cell}multihead_norm.weight": ours["encoder.0.xlstm.output_norm.weight"],
        f"{cell}out_proj.weight": ours["encoder.0.xlstm.output_projection.weight"],
    }
    cell, slstm = "stack.1.time_mixer.fwd_cell.", "encoder.1.xlstm."
    gates = ("input_gate", "forget_gate", "cell_gate", "output_gate")
    state |= {
        f"{cell}gate_proj.weight": torch.stack(
            [ours[f"{slstm}{gate}.weight"] for gate in gates]
        ),
        f"{cell}_recurrent_kernel_": ours[f"{slstm}recurrent_kernel"].reshape(
            2, 8, 4, 8
        ),
        f"{cell}_bias_": ours[f"{slstm}bias"],
        f"{cell}group_norm.weight": ours[f"{slstm}group_norm.weight"] + 1.0,
    }
    return {key: value.clone().contiguous() for key, value in state.items()}


def _published_state(*, state: dict[str, Tensor]) -> dict[str, Tensor]:
    """The official state with one layer per projection, as the published weights store it."""
    state = dict(state)
    cell = "stack.0.time_mixer.fwd_cell."
    names = ("q", "k", "v", "ogate_preact", "igate_preact", "fgate_preact")
    widths = [8, 8, 16, 16, 2, 2]
    for kind in ("weight", "bias"):
        parts = state.pop(f"{cell}in_proj.{kind}").split(widths)
        state |= {
            f"{cell}{name}.{kind}": part.clone()
            for name, part in zip(names, parts, strict=True)
        }
    cell = "stack.1.time_mixer.fwd_cell."
    gates = state.pop(f"{cell}gate_proj.weight")
    for name, weight in zip(("fgate", "igate", "zgate", "ogate"), gates, strict=True):
        state[f"{cell}{name}.weight"] = weight.clone()
    return state


def _official_settings() -> dict[str, Any]:
    templates = {
        cell: {
            "time_mixer": {"model_type": f"bi-{cell}", "num_heads": 2},
            "variate_mixer": {"num_heads": 2},
        }
        for cell in ("mlstm", "slstm")
    }
    return {
        "stack_config": {"templates": templates, "recipe": ["mlstm", "slstm"]},
        "num_blocks": 2,
        "embedding_dim": 16,
        "input_patch_size": 8,
        "output_patch_size": 8,
        "quantiles": [level / 10 for level in range(1, 10)],
        "scaler_cfg": {"use_arcsinh": True, "binaryaware": True},
        "h_expand": 2.0,
        "context_len": 32,
        "input_ff_dim": 32,
        "act_func": "torch.nn.SiLU",
        "stack_out_norm_config": {"eps": 1e-6},
    }


@pytest.mark.parametrize("published", [False, True])
def test_tirex2_loads_the_official_layout(tmp_path: Path, published: bool) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    model = _model().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.01 * torch.randn_like(parameter))
    state = _official_state(model=model)
    if published:
        state = _published_state(state=state)
    safetensors.save_file(state, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(_official_settings()))
    torch.manual_seed(5)
    loaded = _model(official_checkpoint=str(tmp_path)).eval()
    assert loaded.encoder_norm.eps == 1e-6
    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)
    with pytest.raises(ValueError, match="patch_length"):
        _model(official_checkpoint=str(tmp_path), patch_length=4)


def test_tirex2_has_the_papers_parameter_counts() -> None:
    """The paper's 38.4M and 44.1M hold for a head of 9 levels."""
    with torch.device("meta"):
        model = TiRex2(config=TiRex2.Config(num_quantiles=9))
    counts = {True: 0, False: 0}
    for name, parameter in model.named_parameters():
        multivariate = name.startswith("variate_encoder") or ".merge." in name
        counts[multivariate] += parameter.numel()
    assert counts[False] == pytest.approx(38.4e6, rel=0.005)
    assert counts[True] == pytest.approx(44.1e6, rel=0.005)
