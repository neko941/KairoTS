from typing import Any

import torch
from torch import Tensor

from kairots.models.Autoformer import Autoformer
from kairots.models.TimeMixer import TimeMixer
from kairots.models.Transformer import Transformer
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


def test_timemixer_channels_are_independent_without_calendar() -> None:
    model = _model(name="TimeMixer", calendar=False)
    packed = _packed(calendar=False)
    changed = packed.clone()
    changed[:, :16, 0] += torch.randn(2, 16)
    with torch.no_grad():
        assert torch.allclose(
            model(batch_x=packed)[..., 1:], model(batch_x=changed)[..., 1:], atol=1e-6
        )
