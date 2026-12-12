from __future__ import annotations

import importlib.util
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from fixtures.paths import ROOT

REFERENCE = ROOT / "tmp" / "XLinear"
LENGTHS = {"input_length": 24, "output_length": 12}
WIDTHS = {"d_model": 16, "temporal_hidden": 8, "variate_hidden": 5}
DROPOUTS = {
    "temporal_dropout": 0.3,
    "variate_dropout": 0.2,
    "embedding_dropout": 0.1,
    "head_dropout": 0.4,
}


def _model(name: str, *, channels: int, targets: int, **settings: Any) -> Any:
    from kairots.registry import get

    model_type = get(category="models", name=name)
    config = model_type.Config(
        input_channels=channels,
        output_channels=targets,
        **{**LENGTHS, **WIDTHS, **settings},
    )
    return model_type(config=config)


@pytest.mark.parametrize("name", ["XLinear", "XLinearES", "XLinearGT"])
@pytest.mark.parametrize("targets", [5, 2, 1])
def test_forecasts_both_modes_and_backpropagates(name: str, targets: int) -> None:
    model = _model(name, channels=5, targets=targets)
    # The covariate layout carries NaN rows over the horizon.
    rows = 24 if targets == 5 else 36
    batch_x = torch.randn(3, rows, 5)
    batch_x[:, 24:] = torch.nan
    forecast = model(batch_x=batch_x)
    assert forecast.shape == (3, 12, targets)
    assert torch.isfinite(forecast).all()
    forecast.square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_gate_widths_follow_the_mode() -> None:
    multivariate = _model("XLinear", channels=5, targets=5)
    exogenous = _model("XLinear", channels=5, targets=1)
    several = _model("XLinear", channels=5, targets=2)
    assert multivariate.variate_gate.weights[0].in_features == 10
    assert multivariate.global_token.shape == (1, 5, 16)
    assert exogenous.variate_gate.weights[0].in_features == 5
    assert exogenous.global_token.shape == (1, 1, 16)
    assert several.variate_gate.weights[0].in_features == 5
    assert several.global_token.shape == (1, 2, 16)
    assert torch.equal(exogenous.global_token, torch.ones(1, 1, 16))


def test_exogenous_inputs_reach_xlinear_and_gt_but_not_es() -> None:
    batch_x = torch.randn(2, 24, 4)
    changed = batch_x.clone()
    changed[..., 1:] = torch.randn(2, 24, 3)
    for name, reads in (("XLinear", True), ("XLinearES", False), ("XLinearGT", True)):
        model = _model(name, channels=4, targets=1).eval()
        same = torch.equal(model(batch_x=batch_x), model(batch_x=changed))
        assert same is not reads, name


@pytest.mark.parametrize("activation", ["sigmoid", "swish", "tanh", "softmax"])
def test_activation_replaces_both_gates(activation: str) -> None:
    model = _model("XLinear", channels=4, targets=1, activation=activation).eval()
    features = torch.randn(2, 4)
    gate = model.variate_gate
    hidden = gate.weights[:4](features)
    expected = {
        "sigmoid": torch.sigmoid(hidden),
        "swish": hidden * torch.sigmoid(hidden),
        "tanh": torch.tanh(hidden),
        "softmax": torch.softmax(hidden, dim=-1),
    }[activation]
    torch.testing.assert_close(gate(features), features * expected)
    assert type(model.temporal_gate.weights[-1]) is type(gate.weights[-1])


def test_swish_beta_and_softmax_axis_switch_the_open_ablation_choices() -> None:
    features = torch.randn(2, 3, 4)
    swish = _model(
        "XLinear", channels=4, targets=1, activation="swish", swish_beta=2.0
    ).eval()
    hidden = swish.variate_gate.weights[:4](features)
    torch.testing.assert_close(
        swish.variate_gate(features), features * hidden * torch.sigmoid(2.0 * hidden)
    )
    tokens = _model(
        "XLinear", channels=4, targets=1, activation="softmax", softmax_axis="tokens"
    ).eval()
    hidden = tokens.variate_gate.weights[:4](features)
    torch.testing.assert_close(
        tokens.variate_gate(features), features * torch.softmax(hidden, dim=-2)
    )


def test_invalid_settings_and_inputs_fail() -> None:
    for settings in (
        {"activation": "relu"},
        {"softmax_axis": "batch"},
        {"temporal_dropout": 1.0},
        {"d_model": 0},
    ):
        with pytest.raises(ValueError):
            _model("XLinear", channels=3, targets=3, **settings)
    with pytest.raises(ValueError):
        _model("XLinear", channels=3, targets=4)
    with pytest.raises(ValueError):
        _model("XLinearGT", channels=3, targets=1, reference="tslib")
    model = _model("XLinear", channels=3, targets=3)
    for shape in ((2, 23, 3), (2, 24, 4), (24, 3)):
        with pytest.raises(ValueError):
            model(batch_x=torch.randn(*shape))


def test_reproduce_configs_resolve_and_calendar_is_refused() -> None:
    from kairots.__main__ import experiments
    from kairots.config.schema import Experiment

    paths = sorted((ROOT / "configs/reproduce/XLinear").glob("*.json"))
    assert len(paths) == 33
    for path in paths:
        for _, experiment in experiments(path=str(path), arguments=[]):
            targets = 1 if experiment.task.target_channels else None
            assert experiment.model.output_channels == (
                targets or experiment.model.input_channels
            )
    base = {
        "task": {"name": "Forecasting", "calendar": ["HourOfDay"]},
        "data": {"source": {"name": "ETDataset", "variant": "ETTh1"}},
    }
    for name in ("XLinear", "XLinearES", "XLinearGT"):
        with pytest.raises(ValueError, match="task.calendar"):
            Experiment.from_dict(values={**base, "model": {"name": name}})


def test_adam_betas_reach_torch() -> None:
    from kairots.optimizers.Adam import Adam

    parameters = [torch.nn.Parameter(torch.zeros(1))]
    for config, betas in (
        (Adam.Config(), (0.9, 0.999)),
        (Adam.Config(betas=(0.95, 0.999)), (0.95, 0.999)),
    ):
        optimizer = Adam(config=config).build(
            parameters=parameters, learning_rate=0.1, fused=False
        )
        assert optimizer.param_groups[0]["betas"] == betas
    with pytest.raises(ValueError):
        Adam.Config(betas=(1.0, 0.999))


def _reference(path: str) -> ModuleType:
    """One file of the official checkout; its `models` package name is too common to import."""
    source = REFERENCE / path
    if not source.is_file():
        pytest.skip("XLinear reference checkout is missing")
    spec = importlib.util.spec_from_file_location(
        f"xlinear_reference_{source.stem}", source
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as error:
        pytest.skip(f"XLinear reference dependencies are unavailable: {error}")
    return module


def _theirs(variant: str, *, features: str, channels: int, norm: bool) -> Any:
    configs = SimpleNamespace(
        seq_len=24,
        pred_len=12,
        enc_in=channels,
        features=features,
        usenorm=int(norm),
        d_model=WIDTHS["d_model"],
        t_ff=WIDTHS["temporal_hidden"],
        c_ff=WIDTHS["variate_hidden"],
        t_dropout=DROPOUTS["temporal_dropout"],
        c_dropout=DROPOUTS["variate_dropout"],
        embed_dropout=DROPOUTS["embedding_dropout"],
        head_dropout=DROPOUTS["head_dropout"],
    )
    return _reference(f"models/{variant}.py").Model(configs)


def _copy(theirs: Any, ours: Any) -> None:
    """Official parameter names to ours."""
    backbone = theirs.backbone
    names = {"encoder_embedding.value": "projection.0"}
    if hasattr(ours, "global_token"):
        exogenous = hasattr(backbone, "temproal")
        temporal, variate = (
            ("temproal", "cross") if exogenous else ("en_attention", "ex_attention")
        )
        token = backbone.global_token if exogenous else backbone.glob_token
        with torch.no_grad():
            ours.global_token.copy_(token)
        modules = {"temporal_gate": temporal, "variate_gate": variate}
    else:
        modules = {"temporal_gate": "en_attention"}
    for our_name, their_name in modules.items():
        for index in (0, 3):
            names[f"{our_name}.weights.{index}"] = f"{their_name}.weight.{index}"
    for our_name, their_name in names.items():
        ours.get_submodule(our_name).load_state_dict(
            backbone.get_submodule(their_name).state_dict()
        )
    ours.head[1].load_state_dict(theirs.head[1].state_dict())
    # Nothing is left uncopied on either side.
    assert sum(p.numel() for p in ours.parameters()) == sum(
        p.numel() for p in theirs.parameters()
    )


CASES = [
    # official file, official features, our model, targets, extra settings, train mode
    ("XLinear", "M", "XLinear", 7, {}, True),
    ("XLinear", "MS", "XLinear", 1, {}, True),
    ("XLinear_ES", "M", "XLinearES", 7, {}, True),
    # The official ES and GT score only the last channel in MS mode.
    ("XLinear_ES", "MS", "XLinearES", 1, {}, False),
    ("XLinear_GT", "M", "XLinearGT", 7, {}, True),
    ("XLinear_GT", "M", "XLinearGT", 7, {"reference": "code"}, True),
    ("XLinear_GT", "MS", "XLinearGT", 1, {"reference": "code"}, True),
]


@pytest.mark.parametrize("norm", [True, False])
@pytest.mark.parametrize("variant,features,name,targets,extra,train", CASES)
def test_matches_official_code(
    variant: str,
    features: str,
    name: str,
    targets: int,
    extra: dict[str, str],
    train: bool,
    norm: bool,
) -> None:
    torch.manual_seed(3)
    theirs = _theirs(variant, features=features, channels=7, norm=norm)
    ours = _model(
        name,
        channels=7,
        targets=targets,
        use_normalization=norm,
        **DROPOUTS,
        **extra,
    )
    with torch.no_grad():
        for parameter in theirs.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.3)
    _copy(theirs, ours)
    # Official input has the target last; ours has the targets first.
    official = torch.randn(4, 24, 7) * 3 + 1
    batch_x = official.roll(shifts=targets, dims=2)
    for training in (False, True) if train else (False,):
        theirs.train(training)
        ours.train(training)
        torch.manual_seed(11)
        expected = theirs(official.clone())[..., -targets:]
        torch.manual_seed(11)
        actual = ours(batch_x=batch_x)
        difference = (actual - expected).abs().max().item()
        print(
            f"PARITY {name} {features} {extra} norm={norm} train={training} {difference:.3e}"
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_paper_gt_is_the_exogenous_backbone_with_a_token_head() -> None:
    torch.manual_seed(3)
    theirs = _theirs("XLinear", features="MS", channels=7, norm=True).eval()
    ours = _model("XLinearGT", channels=7, targets=1, **DROPOUTS).eval()
    # A head that ignores the gated embedding is the paper's GT.
    token_head = ours.head[1]
    with torch.no_grad():
        theirs.head[1].weight[:, :16] = 0
        theirs.head[1].weight[:, 16:] = token_head.weight
        theirs.head[1].bias.copy_(token_head.bias)
        ours.global_token.copy_(theirs.backbone.global_token)
    for our_name, their_name in (
        ("encoder_embedding.value", "projection.0"),
        ("temporal_gate.weights.0", "temproal.weight.0"),
        ("temporal_gate.weights.3", "temproal.weight.3"),
        ("variate_gate.weights.0", "cross.weight.0"),
        ("variate_gate.weights.3", "cross.weight.3"),
    ):
        ours.get_submodule(our_name).load_state_dict(
            theirs.backbone.get_submodule(their_name).state_dict()
        )
    official = torch.randn(4, 24, 7)
    expected = theirs(official.clone())
    actual = ours(batch_x=official.roll(shifts=1, dims=2))
    print(f"PARITY XLinearGT MS paper {(actual - expected).abs().max().item():.3e}")
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_task_layout_gives_the_official_channel_order() -> None:
    from kairots.tasks.Forecasting import Forecasting

    torch.manual_seed(3)
    theirs = _theirs("XLinear", features="MS", channels=4, norm=True).eval()
    ours = _model("XLinear", channels=4, targets=1, **DROPOUTS).eval()
    _copy(theirs, ours)
    task = Forecasting(
        config=Forecasting.Config(
            input_channels=("a", "b", "c", "d"), target_channels=("b",)
        )
    )
    window = torch.randn(2, 36, 4)
    batch_x, target = task.prepare(
        batch_x=window[:, :24], batch_y=window[:, 24:], output_length=12
    )
    assert torch.equal(target, window[:, 24:, 1:2])
    # The official loader moves the target column last: a, c, d, b.
    expected = theirs(window[:, :24, [0, 2, 3, 1]].clone())
    torch.testing.assert_close(ours(batch_x=batch_x), expected, atol=1e-6, rtol=1e-6)


def test_rate_schedule_matches_official_type3_after_the_first_epoch() -> None:
    from kairots.schedulers.Exponential import Exponential

    tools = _reference("utils/tools.py")
    rate = 1e-3
    theirs = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=rate)
    ours = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=rate)
    scheduler = Exponential(config=Exponential.Config(factor=0.9, hold=3)).build(
        optimizer=ours, iterations=1
    )
    arguments = SimpleNamespace(lradj="type3", learning_rate=rate)
    for epoch in range(10):
        # The paper's formula, counting epochs from 0.
        paper = rate if epoch < 3 else rate * 0.9 ** (epoch - 3)
        assert ours.param_groups[0]["lr"] == pytest.approx(paper)
        assert theirs.param_groups[0]["lr"] == pytest.approx(paper)
        ours.step()
        scheduler.step()
        tools.adjust_learning_rate(theirs, None, epoch + 1, arguments, printout=False)
