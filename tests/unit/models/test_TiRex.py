from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

from kairots.learners.ContiguousPatchMasking import ContiguousPatchMasking
from kairots.metrics.Pinball import Pinball
from kairots.models.TiRex import TiRex
from kairots.models.TiRex2 import TiRex2


def _model(**fields: Any) -> TiRex:
    values: dict[str, Any] = dict(
        input_length=30,
        output_length=10,
        patch_length=8,
        d_model=16,
        d_ff=32,
        encoder_layers=2,
        heads=2,
    )
    torch.manual_seed(0)
    return TiRex(config=TiRex.Config(**{**values, **fields}))


def _learner(**fields: Any) -> ContiguousPatchMasking:
    return ContiguousPatchMasking(config=ContiguousPatchMasking.Config(**fields))


def test_tirex_has_the_papers_parameter_count() -> None:
    with torch.device("meta"):
        model = TiRex(config=TiRex.Config())
    total = sum(parameter.numel() for parameter in model.parameters())
    assert total == pytest.approx(35e6, rel=0.02)


@pytest.mark.parametrize("rollout", ["masked", "autoregressive"])
@pytest.mark.parametrize("mlstm_at", [(), (1,), (0, 1)])
def test_tirex_forecasts_each_series_alone_in_its_own_scale(
    rollout: str, mlstm_at: tuple[int, ...]
) -> None:
    model = _model(rollout=rollout, mlstm_at=mlstm_at).eval()
    batch_x = torch.randn(3, 30, 2)
    batch_x[0, :5, 0] = torch.nan
    with torch.no_grad():
        levels = model(batch_x=batch_x)
        alone = model(batch_x=batch_x[:1, :, :1] * 100 + 7)
    assert levels.shape == (3, 10, 2, 9)
    assert levels.isfinite().all()
    torch.testing.assert_close(alone, levels[:1, :, :1] * 100 + 7, atol=1e-2, rtol=1e-4)


@pytest.mark.parametrize("mlstm_at", [(), (0, 1)])
def test_tirex_predicts_a_patch_only_from_earlier_patches(
    mlstm_at: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _model(mlstm_at=mlstm_at)
    # The statistics span the whole series by design, so hold them fixed here.
    for name in ("scale", "unscale"):
        monkeypatch.setattr(model, name, lambda *, rows: rows)
    series = torch.randn(1, 40, 1)
    changed = series.clone()
    changed[:, 16:24] += 5.0
    with torch.no_grad():
        moved = (model(batch_x=series) != model(batch_x=changed)).any(-1)[0, :, 0]
    # Outputs start at the second patch: step 8.
    assert not moved[:16].any()
    assert moved[16:].all()


def test_masking_hides_whole_runs_and_keeps_the_targets() -> None:
    torch.manual_seed(0)
    model = _model()
    batch_x, batch_y = torch.randn(64, 30, 2), torch.randn(64, 10, 2)
    learner = _learner(maximum_run=2, maximum_probability=1.0)
    ((inputs, target),) = learner._series(model=model, batches=[(batch_x, batch_y)])
    series = torch.cat([batch_x, batch_y], dim=1)
    torch.testing.assert_close(target, series[:, 8:], rtol=0, atol=0)
    hidden = inputs.isnan().reshape(64, 5, 8, 2)
    assert (hidden.all(2) == hidden.any(2)).all()
    assert 0.2 < hidden.float().mean() < 0.8
    assert torch.equal(inputs[~inputs.isnan()], series[~inputs.isnan()])


def test_masking_run_length_and_rate_limits() -> None:
    torch.manual_seed(0)
    model = _model()
    batches = [(torch.randn(4, 30, 1), torch.randn(4, 10, 1))]
    ((inputs, _),) = _learner(maximum_run=0)._series(model=model, batches=batches)
    assert inputs.isfinite().all()
    learner = _learner(maximum_run=0, mask_horizon=True)
    ((inputs, target),) = learner._series(model=model, batches=batches)
    assert inputs[:, 30:].isnan().all()
    assert inputs[:, :30].isfinite().all()
    assert target.isfinite().all()


def test_masking_fills_the_horizon_of_a_covariate_input() -> None:
    model = TiRex2(
        config=TiRex2.Config(
            input_length=16,
            output_length=8,
            output_channels=1,
            patch_length=8,
            d_model=16,
            d_ff=32,
            encoder_layers=1,
            heads=2,
            mlstm_at=(0,),
        )
    )
    batch_x = torch.randn(2, 24, 3)
    batch_x[:, 16:, :2] = torch.nan
    batch_y = torch.randn(2, 8, 1)
    ((inputs, target),) = _learner(maximum_run=0)._series(
        model=model, batches=[(batch_x, batch_y)]
    )
    assert torch.equal(inputs[:, 16:, :1], batch_y)
    assert inputs[:, 16:, 1].isnan().all()
    assert torch.equal(target, torch.cat([batch_x[:, 8:16, :1], batch_y], dim=1))


def test_tirex_learns_a_periodic_series() -> None:
    model = _model(d_model=32, d_ff=64)
    learner = _learner(learning_rate=3e-3)
    phase = 6.28 * torch.rand(64, 1, 1)
    wave = torch.sin(torch.arange(40.0).view(1, -1, 1) * 0.785 + phase)
    batch = (wave[:, :30], wave[:, 30:])

    def loss() -> float:
        model.eval()
        with torch.no_grad():
            prediction: Tensor = model(batch_x=batch[0])
        return float(_pinball()(prediction=prediction, target=batch[1]))

    before = loss()
    learner.fit_epoch(
        model=model,
        optimizer=learner.optimizer(model=model),
        batches=[batch] * 80,
        device=torch.device("cpu"),
        loss_function=_pinball(),
        regularizer=lambda: 0.0,
    )
    assert loss() < 0.5 * before


def _pinball() -> Pinball:
    return Pinball(config=Pinball.Config())


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"d_model": 18, "heads": 2}, "divide by 2"),
        ({"mlstm_at": (2,)}, "mlstm_at"),
        ({"rollout": "autoregressive", "num_quantiles": 4}, "median"),
    ],
)
def test_tirex_config_limits(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model(**fields)
