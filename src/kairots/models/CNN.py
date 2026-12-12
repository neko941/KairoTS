"""Classify time series with temporal convolutions and global pooling.

Title: HeteroFL: Computation and Communication Efficient Federated Learning for Heterogeneous Clients
Authors: Diao et al.
Venue: International Conference on Learning Representations, 2021
DOI: none
Preprint: arXiv:2010.01264v3
Code: https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/tree/cc40f3e46b0fab5364d62a1bb623d3764daf179d
ID: 957
Family: Model > Convolutional
Tasks: Classification, Language modeling
OpenReview: https://openreview.net/forum?id=TNkPBBYFkXg

HeteroFL's CNN (Diao, Ding and Tarokh, ICLR 2021, arXiv:2010.01264v3; official src/models/conv.py at commit cc40f3e).

`hidden_sizes` blocks (64, 128, 256, 512 in the official config): convolution (kernel 3, stride 1, padding 1), batch norm, ReLU and max pooling by 2.
The last block has no pooling; global average pooling and a linear layer give the class scores.
Batch norm keeps cumulative statistics (momentum None), as the official code does.
The training Scaler in `PartialTraining` sits between each convolution and its batch norm.
The official initialization: batch-norm weights 1 and biases 0, linear biases 0, PyTorch defaults otherwise.

The layers are the official 2-D ones (Conv2d 3x3, BatchNorm2d, MaxPool2d 2): a series `[B, L, C]` is a one-channel image `[B, 1, L, C]`.
Adaptation: pooling rounds sizes up (`ceil_mode`), so a short variable axis (3 channels) keeps one position; on even sizes it equals the official pooling.

`width_layout` names each block's width (`hidden/<block>`) on every axis that reads or writes it, so sub-model strategies shrink every block.
"""

from dataclasses import dataclass

from torch import Tensor, nn

from kairots.models.base import Model


class CNN(Model):
    GROUP = "Convolutional"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "CNN"
        head: str = "Classification"
        input_length: int = 96
        input_channels: int = 7
        num_classes: int = 2
        hidden_sizes: tuple[int, ...] = (64, 128, 256, 512)

        def __post_init__(self) -> None:
            if not self.hidden_sizes or min(self.hidden_sizes) < 1:
                raise ValueError("CNN needs at least one positive hidden size")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        widths = (1, *config.hidden_sizes)
        self.blocks = nn.ModuleList(
            _Block(
                channels=channels,
                width=width,
                pool=index < len(config.hidden_sizes) - 1,
            )
            for index, (channels, width) in enumerate(zip(widths, widths[1:]))
        )
        self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_classes)
        nn.init.zeros_(self.classifier.bias)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        features = batch_x.unsqueeze(1)
        for block in self.blocks:
            features = block(features)
        return self.classifier(features.mean(dim=(2, 3)))

    def width_layout(self, *, name: str) -> dict[int, tuple[int, int, str, int]]:
        """{axis: (1, 1, field, width)} of parameter `name`: the block widths it reads or writes."""
        sizes = self.config.hidden_sizes
        parts = name.split(".")
        if parts[0] == "classifier":
            return (
                {1: (1, 1, f"hidden/{len(sizes) - 1}", sizes[-1])}
                if parts[-1] == "weight"
                else {}
            )
        if parts[0] != "blocks" or parts[-1] == "num_batches_tracked":
            return {}
        index = int(parts[1])
        layout = {0: (1, 1, f"hidden/{index}", sizes[index])}
        if parts[2] == "convolution" and parts[-1] == "weight" and index > 0:
            layout[1] = (1, 1, f"hidden/{index - 1}", sizes[index - 1])
        return layout


class _Block(nn.Module):
    def __init__(self, *, channels: int, width: int, pool: bool) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(channels, width, 3, 1, 1)
        self.norm = nn.BatchNorm2d(width, momentum=None)
        self.pool = nn.MaxPool2d(2, ceil_mode=True) if pool else nn.Identity()

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        return self.pool(nn.functional.relu(self.norm(self.convolution(values))))
