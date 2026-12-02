from typing import Any

import pytest
import torch

from kairots.layers.RevIN import RevIN
from kairots.models.PatchTST import POSITIONAL, PatchTST
from kairots.schedulers.Exponential import Exponential


def _model(**fields: Any) -> PatchTST:
    base = dict(
        input_length=32,
        output_length=8,
        input_channels=3,
        d_model=16,
        d_ff=32,
        attention_heads=4,
        encoder_layers=2,
        patch_length=8,
        stride=4,
        dropout=0.0,
    )
    return PatchTST(config=PatchTST.Config(**{**base, **fields})).eval()


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"padding_patch": "none"},
        {"patch_length": 1, "stride": 1},
        {"revin": False},
        {"affine": True, "subtract_last": True},
        {"decomposition": True, "kernel_size": 5},
        {"individual": True},
        {"norm": "layer", "pre_norm": True},
        {"residual_attention": False, "activation": "relu"},
        *({"positional": kind, "learn_positional": False} for kind in POSITIONAL),
    ],
)
def test_every_option_forecasts_each_channel(fields: dict[str, Any]) -> None:
    torch.manual_seed(0)
    output = _model(**fields)(batch_x=torch.randn(4, 32, 3))
    assert output.shape == (4, 8, 3) and torch.isfinite(output).all()


def test_patch_count_follows_the_paper() -> None:
    # N = floor((L - P) / S) + 2 with end padding, one fewer without.
    assert _model().backbone.patches == (32 - 8) // 4 + 2
    assert _model(padding_patch="none").backbone.patches == (32 - 8) // 4 + 1


def test_channels_are_independent() -> None:
    torch.manual_seed(0)
    model, batch_x = _model(), torch.randn(4, 32, 3)
    changed = batch_x.clone()
    changed[..., 0] += torch.randn(4, 32)
    assert torch.allclose(
        model(batch_x=batch_x)[..., 1:], model(batch_x=changed)[..., 1:], atol=1e-6
    )


def test_instance_normalization_follows_a_level_shift() -> None:
    torch.manual_seed(0)
    model, batch_x = _model(), torch.randn(4, 32, 3)
    assert torch.allclose(
        model(batch_x=batch_x + 5.0), model(batch_x=batch_x) + 5.0, atol=1e-4
    )


def test_revin_subtract_last_centers_on_the_last_step() -> None:
    layer = RevIN(input_channels=2, affine=False, subtract_last=True)
    features = torch.randn(3, 10, 2)
    normalized = layer(features=features, mode="norm")
    assert torch.allclose(normalized[:, -1], torch.zeros(3, 2), atol=1e-6)
    assert torch.allclose(
        layer(features=normalized, mode="denorm"), features, atol=1e-5
    )


def test_exponential_hold_is_the_type3_schedule() -> None:
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    scheduler = Exponential(config=Exponential.Config(factor=0.9, hold=3)).build(
        optimizer=optimizer, iterations=10
    )
    rates = []
    for _ in range(6):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates == pytest.approx([1.0, 1.0, 1.0, 1.0, 0.9, 0.81])


def test_table3_configs_follow_the_official_scripts() -> None:
    from kairots.__main__ import experiments

    def first(name: str) -> list:
        path = f"configs/reproduce/PatchTST/Table3-PatchTST-{name}.json"
        return experiments(path=path, arguments=[])

    etth1 = first("ETTh1")
    assert {run.data.split.input_length for _, run in etth1} == {336, 512}
    run = etth1[0][1]
    assert (run.model.d_model, run.model.attention_heads, run.model.dropout) == (
        16,
        4,
        0.3,
    )
    assert (run.scheduler.factor, run.scheduler.hold) == (0.9, 3)
    electricity = first("Electricity")[0][1]
    assert electricity.scheduler.warmup_fraction == 0.2
    assert electricity.data.source.batch_size == 32
    ili = first("ILI")[0][1]
    assert (ili.model.patch_length, ili.model.stride, ili.data.split.input_length) == (
        24,
        2,
        104,
    )
    assert ili.scheduler is None or ili.scheduler.name == "Constant"


def test_masked_patches_hide_whole_patches_of_the_normalized_window() -> None:
    from kairots.tasks.MaskedPatches import MaskedPatches

    task = MaskedPatches(
        config=MaskedPatches.Config(patch_length=4, stride=4, mask_ratio=0.4)
    )
    batch_x = torch.randn(5, 30, 2) * 3 + 7
    model_input, target = task.prepare(
        batch_x=batch_x,
        batch_y=batch_x[:, :3],
        output_length=3,
        generator=torch.Generator().manual_seed(0),
    )
    # N = 7 patches of the last 28 steps; int(7 * 0.6) = 4 kept per sample and channel.
    assert model_input.shape == target.shape == (5, 28, 2)
    hidden = target.isfinite().reshape(5, 7, 4, 2)
    assert (hidden.all(2) == hidden.any(2)).all() and (hidden.all(2).sum(1) == 3).all()
    normalized = (batch_x - batch_x.mean(1, keepdim=True)) / torch.sqrt(
        batch_x.var(1, keepdim=True, unbiased=False) + 1e-5
    )
    assert torch.allclose(
        target.nan_to_num(), torch.where(target.isfinite(), normalized[:, 2:], 0.0)
    )
    assert torch.allclose(
        model_input, torch.where(target.isfinite(), 0.0, normalized[:, 2:])
    )


def test_pretraining_reconstructs_patches_and_its_encoder_transfers() -> None:
    torch.manual_seed(0)
    shared = dict(
        padding_patch="trim_start",
        stride=8,
        residual_attention=False,
        activation="relu",
    )
    pretrained = _model(head="Imputation", **shared)
    output = pretrained(batch_x=torch.randn(4, 32, 3))
    assert output.shape == (4, 32, 3) and torch.isfinite(output).all()
    forecaster = _model(dropout_before_head=True, **shared)
    state = forecaster.state_dict()
    moved = {
        key
        for key, value in pretrained.state_dict().items()
        if key in state and value.shape == state[key].shape
    }
    assert set(state) - moved == {"backbone.head.0.weight", "backbone.head.0.bias"}
    with pytest.raises(ValueError, match="pre-training"):
        _model(head="Imputation")


def test_trim_start_drops_the_oldest_steps() -> None:
    torch.manual_seed(0)
    model = _model(
        padding_patch="trim_start", stride=5, revin=False, shared_projection=False
    )
    batch_x = torch.randn(2, 32, 3)
    changed = batch_x.clone()
    changed[:, :2] += 1.0  # (32 - 8) % 5 = 4 leading steps are unused.
    assert torch.equal(model(batch_x=batch_x), model(batch_x=changed))


def test_one_cycle_restarts_each_cycle_at_its_scaled_peak() -> None:
    from kairots.schedulers.OneCycle import OneCycle

    optimizer = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0)
    config = OneCycle.Config(
        maximum_rate=0.1, cycle_lengths=(1, 2), cycle_scales=(1.0, 0.5)
    )
    scheduler = OneCycle(config=config).build(optimizer=optimizer, iterations=30)
    rates = []
    for _ in range(30):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == pytest.approx(0.1 / 25) and rates[10] == pytest.approx(0.05 / 25)
    assert max(rates[:10]) == pytest.approx(0.1) and max(rates[10:]) == pytest.approx(
        0.05
    )


def test_rate_finder_restores_the_model_and_keeps_its_rate() -> None:
    from kairots.schedulers.OneCycle import OneCycle

    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0)
    config = OneCycle.Config(find_rate=True, finder_steps=30)
    scheduler = OneCycle(config=config).build(optimizer=optimizer, iterations=10)
    batches = [(torch.randn(8, 3), torch.randn(8, 1)) for _ in range(4)]

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(batch[0]), batch[1])
        loss.backward()
        optimizer.step()
        return loss.item()

    scheduler.find(model=model, batches=batches, train_step=step)
    assert all(
        torch.equal(model.state_dict()[key], value) for key, value in before.items()
    )
    assert not optimizer.state and scheduler.rate != config.maximum_rate
    assert optimizer.param_groups[0]["lr"] == pytest.approx(scheduler.rate / 25)
    resumed = OneCycle(config=config).build(
        optimizer=torch.optim.Adam(model.parameters()), iterations=10
    )
    resumed.load_state_dict(scheduler.state_dict())
    assert resumed.rate == scheduler.rate


def test_centralized_freezes_only_the_first_rounds() -> None:
    from types import SimpleNamespace

    from kairots.strategies.Centralized import Centralized

    strategy = Centralized(
        config=Centralized.Config(frozen=("backbone.encoder.*",), frozen_rounds=2)
    )
    worker = SimpleNamespace(
        records={0: None}, update=lambda *, job, client, client_ids: client.frozen
    )
    frozen = [
        strategy.client_update(
            worker=worker, job=SimpleNamespace(operation_id=(round_, 0, "fit"))
        )
        for round_ in range(4)
    ]
    assert frozen == [("backbone.encoder.*",)] * 2 + [()] * 2
