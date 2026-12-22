"""Causal depthwise convolution shared by the xLSTM mLSTM and sLSTM layers.

The official xLSTM code pads on both sides by `kernel_size - 1` and keeps the first `steps` outputs (`components/conv.py` at NX-AI/xlstm@b6ef486e).
Each output therefore depends only on the current and earlier inputs.
"""

from torch import Tensor, nn


class CausalConv1d(nn.Module):
    """Depthwise causal convolution over `(batch, steps, channels)` features."""

    def __init__(self, *, channels: int, kernel_size: int, bias: bool = True) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if kernel_size < 0:
            raise ValueError("kernel_size must be non-negative")
        self.channels = channels
        self.kernel_size = kernel_size
        self.convolution: nn.Conv1d | None = (
            None
            if kernel_size == 0
            else nn.Conv1d(
                channels,
                channels,
                kernel_size,
                padding=kernel_size - 1,
                groups=channels,
                bias=bias,
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.convolution is not None:
            self.convolution.reset_parameters()

    def forward(self, *, features: Tensor) -> Tensor:
        if self.convolution is None:
            return features
        steps = features.shape[1]
        convolved = self.convolution(features.transpose(1, 2))
        return convolved[:, :, :steps].transpose(1, 2).contiguous()
