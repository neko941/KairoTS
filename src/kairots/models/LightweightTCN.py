"""Detect seizures with depthwise-separable temporal convolutions.

Title: Pediatric EEG seizure detection using a lightweight temporal convolutional network: recording-case-level spectral insights from the CHB-MIT dataset
Authors: Pedram et al.
Venue: Results in Engineering, 2026
DOI: 10.1016/j.rineng.2026.113259
Preprint: none
Code: none
ID: 4036664
Family: Model > Convolutional > Over time
Tasks: Classification

Input is a raw window `[B, 2048, 18]`: 8 s of the 18 bipolar CHB-MIT channels at 256 Hz, unfiltered and unscaled.
A stem Conv1D (64 filters, kernel 11), batch norm, Swish and spatial dropout 0.1 feed five depthwise-separable residual (DS-Res) blocks.
Block `i` has `filters[i]` channels and dilation `dilations[i]`: two separable convolutions (kernel 7), each with batch norm and Swish.
Then come spatial dropout and a squeeze-and-excitation (SE) module, plus the block input.
After each of the first four blocks a Conv1D (kernel 3, stride 2) halves the length and widens to the next block's filters.
Global average pooling, dropout 0.4, a 128-unit dense layer with batch norm and Swish, dropout 0.2 and one unit give the seizure logit.
It is returned as the class scores `[0, logit]`, so softmax gives the paper's sigmoid probability.

Fig. 1 and Sec. 2.2 give the layers and the 709,697 parameters (Keras count, batch-norm statistics included).
That count fixes what the text leaves open: biases on every convolution and dense layer, SE reduction 4 and no residual projection.
It also fixes batch norm after the stem, after each separable convolution and on the 128-unit layer.
Unstated, set here: the block's spatial dropout (0.1, as the stem) and the order inside the block (Fig. 1).
The second separable convolution takes the block's dilation.
The Keras defaults of the TensorFlow model apply: Glorot-uniform weights, zero biases and "same" padding.
Batch norm uses momentum 0.01 and epsilon 1e-3 in torch terms.
`squeeze_excitation` and `dilated` off give the paper's Table 3 ablations.
"""

from dataclasses import dataclass

from torch import Tensor, nn
from torch.nn import functional

from kairots.models.base import Model


class LightweightTCN(Model):
    GROUP = "Convolutional > Over time"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "LightweightTCN"
        head: str = "Classification"
        input_length: int = 2048
        input_channels: int = 18
        num_classes: int = 2
        stem_filters: int = 64
        stem_kernel: int = 11
        filters: tuple[int, ...] = (64, 128, 128, 192, 256)
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
        kernel: int = 7
        se_reduction: int = 4
        spatial_dropout: float = 0.1
        pooled_dropout: float = 0.4
        dense: int = 128
        dense_dropout: float = 0.2
        squeeze_excitation: bool = True
        # False sets every dilation to 1 (Table 3 "without dilated convolutions").
        dilated: bool = True

        def __post_init__(self) -> None:
            if self.num_classes != 2:
                raise ValueError("LightweightTCN is a binary detector: num_classes 2")
            if len(self.filters) != len(self.dilations) or not self.filters:
                raise ValueError("LightweightTCN needs one dilation per block")
            if self.stem_filters != self.filters[0]:
                raise ValueError("LightweightTCN stem_filters must equal filters[0]")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.stem = nn.Sequential(
            _Same(
                convolution=nn.Conv1d(
                    config.input_channels, config.stem_filters, config.stem_kernel
                )
            ),
            _norm(channels=config.stem_filters),
            nn.SiLU(),
            nn.Dropout1d(config.spatial_dropout),
        )
        blocks: list[nn.Module] = []
        count = len(config.filters)
        for index, (width, dilation) in enumerate(
            zip(config.filters, config.dilations)
        ):
            blocks.append(
                _Block(
                    width=width,
                    kernel=config.kernel,
                    dilation=dilation if config.dilated else 1,
                    reduction=config.se_reduction if config.squeeze_excitation else 0,
                    dropout=config.spatial_dropout,
                )
            )
            if index < count - 1:
                blocks.append(
                    _Same(
                        convolution=nn.Conv1d(
                            width, config.filters[index + 1], 3, stride=2
                        )
                    )
                )
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Dropout(config.pooled_dropout),
            nn.Linear(config.filters[-1], config.dense),
            _norm(channels=config.dense),
            nn.SiLU(),
            nn.Dropout(config.dense_dropout),
            nn.Linear(config.dense, 1),
        )
        for module in self.modules():
            if isinstance(module, nn.Conv1d | nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        features = self.blocks(self.stem(batch_x.transpose(1, 2)))
        logit = self.head(features.mean(dim=2))
        return functional.pad(logit, (1, 0))


class _Same(nn.Module):
    """Keras "same" padding: the extra pad of an odd total goes to the end."""

    def __init__(self, *, convolution: nn.Conv1d) -> None:
        super().__init__()
        self.convolution = convolution

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        convolution = self.convolution
        stride, dilation = convolution.stride[0], convolution.dilation[0]
        span = dilation * (convolution.kernel_size[0] - 1) + 1
        length = values.shape[-1]
        total = max((-(-length // stride) - 1) * stride + span - length, 0)
        return convolution(functional.pad(values, (total // 2, total - total // 2)))


class _Block(nn.Module):
    def __init__(
        self, *, width: int, kernel: int, dilation: int, reduction: int, dropout: float
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for _ in range(2):
            layers += [
                _Same(
                    convolution=nn.Conv1d(
                        width,
                        width,
                        kernel,
                        dilation=dilation,
                        groups=width,
                        bias=False,
                    )
                ),
                nn.Conv1d(width, width, 1),
                _norm(channels=width),
                nn.SiLU(),
            ]
        layers.append(nn.Dropout1d(dropout))
        self.body = nn.Sequential(*layers)
        self.excitation = (
            nn.Sequential(
                nn.Linear(width, width // reduction),
                nn.ReLU(),
                nn.Linear(width // reduction, width),
                nn.Sigmoid(),
            )
            if reduction
            else None
        )

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        features = self.body(values)
        if self.excitation is not None:
            features = features * self.excitation(features.mean(dim=2))[:, :, None]
        return values + features


def _norm(*, channels: int) -> nn.BatchNorm1d:
    return nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01)
