"""Group the channels of a sensor network by sensor, for models that treat sensors as graph nodes."""

import torch
from torch import Tensor


def sensor_layout(
    *, channel_names: tuple[str, ...], input_channels: int, output_channels: int
) -> tuple[list[str], Tensor, Tensor]:
    """Sensor names, each sensor's input columns, and its forecast columns.

    Names are `<sensor>/<feature>`, as `data.source.combine: NodeConcat` writes them.
    Targets come first in model order.
    Without names every channel is a sensor."""
    names = channel_names or tuple(map(str, range(input_channels)))
    columns: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        columns.setdefault(name.rpartition("/")[0] or name, []).append(index)
    outputs = [
        [index for index in indices if index < output_channels]
        for indices in columns.values()
    ]
    if len({len(indices) for indices in columns.values()}) > 1:
        raise ValueError("a sensor graph needs the same features for every sensor")
    if len({len(indices) for indices in outputs}) > 1:
        raise ValueError(
            "a sensor graph needs the same target features for every sensor"
        )
    return list(columns), torch.tensor(list(columns.values())), torch.tensor(outputs)
