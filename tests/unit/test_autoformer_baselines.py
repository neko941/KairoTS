"""Autoformer, vanilla Transformer and TimeMixer: options, packed calendar input and the parts parity cannot see."""

from typing import Any

import pytest
import torch
from torch import Tensor

from kairots.config.schema import Experiment
from kairots.models.Autoformer import Autoformer, _AutoCorrelation
from kairots.models.TimeMixer import TimeMixer
from kairots.models.Transformer import Transformer, _Attention
from kairots.tasks.Forecasting import Forecasting

CALENDAR = ("MonthOfYear", "DayOfMonth", "DayOfWeek", "HourOfDay")
SMALL: dict[str, Any] = dict(
    input_length=16, output_length=4, input_channels=3, d_model=8, d_ff=16, dropout=0.0
)


def _model(*, name: str, calendar: bool, **fields: Any) -> torch.nn.Module:
    torch.manual_seed(0)
    fields = {**SMALL, "calendar_channels": 4 if calendar else 0, **fields}
    if name == "TimeMixer":
        return TimeMixer(
            config=TimeMixer.Config(down_sampling_layers=2, moving_average=3, **fields)
        ).eval()
    fields.update(label_length=8, attention_heads=2)
    if name == "Autoformer":
        return Autoformer(config=Autoformer.Config(moving_average=5, **fields)).eval()
    return Transformer(config=Transformer.Config(**fields)).eval()


def _packed(*, calendar: bool, future_value: float = 0.0) -> Tensor:
    task = Forecasting(
        config=Forecasting.Config(
            input_channels=("a", "b", "c"),
            target_channels=("a", "b", "c"),
            calendar=CALENDAR if calendar else (),
        )
    )
    generator = torch.Generator().manual_seed(1)
    marks = 4 if calendar else 0
    history = torch.randn(2, 16, 3 + marks, generator=generator)
    future = torch.randn(2, 4, 3 + marks, generator=generator)
    if calendar:
        history[..., 3:] = torch.rand(2, 16, 4, generator=generator) - 0.5
        future[..., 3:] = torch.rand(2, 4, 4, generator=generator) - 0.5
    future[..., :3] += future_value
    packed, _ = task.prepare(batch_x=history, batch_y=future, output_length=4)
    return packed


OPTIONS = [
    ("Transformer", {}),
    ("Transformer", {"calendar_embedding": "fixed", "activation": "relu"}),
    ("Transformer", {"calendar_embedding": "learned"}),
    ("Autoformer", {}),
    ("Autoformer", {"calendar_embedding": "fixed", "correlation_factor": 3}),
    ("Autoformer", {"calendar_embedding": "learned", "activation": "relu"}),
    ("TimeMixer", {}),
    ("TimeMixer", {"channel_independence": False}),
    ("TimeMixer", {"decomposition_method": "dft", "top_k": 2}),
    ("TimeMixer", {"down_sampling_method": "max", "use_normalization": False}),
    ("TimeMixer", {"down_sampling_method": "conv", "future_calendar": True}),
    ("TimeMixer", {"calendar_embedding": "fixed", "channel_independence": False}),
]


@pytest.mark.parametrize("name,fields", OPTIONS)
@pytest.mark.parametrize("calendar", [True, False])
def test_every_option_ignores_future_values(
    name: str, fields: dict, calendar: bool
) -> None:
    if fields.get("future_calendar") and not calendar:
        pytest.skip("future_calendar needs calendar features")
    model = _model(name=name, calendar=calendar, **fields)
    with torch.no_grad():
        output = model(batch_x=_packed(calendar=calendar))
        poisoned = model(batch_x=_packed(calendar=calendar, future_value=1e5))
    assert output.shape == (2, 4, 3) and output.isfinite().all()
    assert torch.equal(output, poisoned)


@pytest.mark.parametrize("name", ["Transformer", "Autoformer", "TimeMixer"])
def test_calendar_reaches_the_forecast(name: str) -> None:
    fields = {"future_calendar": True} if name == "TimeMixer" else {}
    model = _model(name=name, calendar=True, **fields)
    packed = _packed(calendar=True)
    changed = packed.clone()
    changed[:, 16:, -1] = 0.5
    with torch.no_grad():
        assert not torch.equal(model(batch_x=packed), model(batch_x=changed))


def test_transformer_decoder_self_attention_is_causal() -> None:
    torch.manual_seed(0)
    attention = _Attention(
        config=Transformer.Config(**SMALL, label_length=8, attention_heads=2),
        causal=True,
    ).eval()
    inputs = torch.randn(2, 6, 8)
    changed = inputs.clone()
    changed[:, 4:] += 1
    assert torch.allclose(
        attention(inputs, inputs)[:, :4], attention(changed, changed)[:, :4]
    )
    assert not torch.allclose(
        attention(inputs, inputs)[:, 4:], attention(changed, changed)[:, 4:]
    )


def test_auto_correlation_training_and_inference_agree_on_one_series() -> None:
    # One series: the batch-shared delays of training equal the per-series ones of inference.
    torch.manual_seed(0)
    layer = _AutoCorrelation(
        config=Autoformer.Config(
            **SMALL, label_length=8, attention_heads=2, correlation_factor=2
        )
    )
    inputs = torch.randn(1, 16, 8)
    training = layer.train()(inputs, inputs)
    assert torch.allclose(training, layer.eval()(inputs, inputs), atol=1e-6)


def test_timemixer_channels_are_independent_without_calendar() -> None:
    model = _model(name="TimeMixer", calendar=False)
    packed = _packed(calendar=False)
    changed = packed.clone()
    changed[:, :16, 0] += torch.randn(2, 16)
    with torch.no_grad():
        assert torch.allclose(
            model(batch_x=packed)[..., 1:], model(batch_x=changed)[..., 1:], atol=1e-6
        )


@pytest.mark.parametrize("name", ["Transformer", "Autoformer", "TimeMixer"])
def test_experiment_fills_calendar_and_checks_its_order(name: str) -> None:
    base = {
        "model": {"name": name},
        "task": {"name": "Forecasting", "calendar": CALENDAR},
    }
    assert Experiment.from_dict(values=base).model.calendar_channels == 4
    reordered = {"name": "Forecasting", "calendar": CALENDAR[::-1]}
    Experiment.from_dict(values={**base, "task": reordered})  # timeF takes any order
    with pytest.raises(ValueError, match="calendar"):
        Experiment.from_dict(
            values={
                "model": {"name": name, "calendar_embedding": "fixed"},
                "task": reordered,
            }
        )
