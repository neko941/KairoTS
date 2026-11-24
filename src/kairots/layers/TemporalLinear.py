"""One linear map over time for every channel, shared or one per channel (LTSF-Linear's `individual`)."""

import torch
from torch import Tensor, nn


class TemporalLinear(nn.Module):
    def __init__(
        self,
        *,
        input_length: int,
        output_length: int,
        input_channels: int,
        individual: bool,
    ) -> None:
        super().__init__()
        if min(input_length, output_length, input_channels) <= 0:
            raise ValueError("TemporalLinear dimensions must be positive")
        count = input_channels if individual else 1
        self.linears = nn.ModuleList(
            nn.Linear(input_length, output_length) for _ in range(count)
        )

    def forward(self, *, batch_x: Tensor) -> Tensor:
        """`[B, input_length, C]` to `[B, output_length, C]`."""
        if batch_x.ndim != 3 or batch_x.shape[1] != self.linears[0].in_features:
            raise ValueError(
                "batch_x must have shape [batch, input_length, input_channels]"
            )
        if len(self.linears) == 1:
            return self.linears[0](batch_x.transpose(1, 2)).transpose(1, 2)
        return torch.stack(
            [
                linear(batch_x[:, :, channel])
                for channel, linear in enumerate(self.linears)
            ],
            dim=2,
        )
