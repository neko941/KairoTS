"""Center each channel at its last observation before linear projection.

Title: Are Transformers Effective for Time Series Forecasting?
Authors: Zeng et al.
Venue: AAAI Conference on Artificial Intelligence, 2023
DOI: 10.1609/aaai.v37i9.26317
Preprint: arXiv:2205.13504v3
Code: https://github.com/cure-lab/LTSF-Linear/tree/0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6
ID: 180
Family: Model > Linear > Trained
Tasks: Forecasting

Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv:2205.13504v3, Section 3.1.
Official code: cure-lab/LTSF-Linear@0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6, `models/NLinear.py`.

The subtraction is a simple normalization for distribution shift, not a trainable step.
The subtracted step `[:, -1:, :]` is detached, so no gradient flows through it, as in the official implementation.
The linear map works on `[batch, channels, input_length]` and outputs exactly `output_length` steps, to which the last step is added back.
`individual` false (the default) shares one map across channels; true gives each channel its own map, the official option.
Both use the native `nn.Linear` initialization.
"""

from dataclasses import dataclass

from torch import Tensor

from kairots.layers.TemporalLinear import TemporalLinear
from kairots.models.base import Model


class NLinear(Model):
    GROUP = "Linear > Trained"

    @dataclass(kw_only=True)
    class Config:
        name: str = "NLinear"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 24
        input_channels: int = 7
        individual: bool = False

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.temporal = TemporalLinear(
            input_length=config.input_length,
            output_length=config.output_length,
            input_channels=config.input_channels,
            individual=config.individual,
        )

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        last = batch_x[:, -1:, :].detach()
        return self.temporal(batch_x=batch_x - last) + last
