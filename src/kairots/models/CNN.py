"""Classify time series with temporal convolutions and global pooling.

Title: HeteroFL: Computation and Communication Efficient Federated Learning for Heterogeneous Clients
Authors: Diao et al.
Venue: International Conference on Learning Representations, 2021
DOI: none
Preprint: arXiv:2010.01264v3
Code: https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/tree/cc40f3e46b0fab5364d62a1bb623d3764daf179d
ID: 957
Family: Model > Convolutional > Over time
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

Early exits serve the depth-scaling strategies (ScaleFL, DepthFL); with the defaults the model is unchanged.
`exits` lists the blocks (0-based, before the last) followed by an exit classifier, and `depth` builds only the first blocks.
A model cut before the last block has no final classifier: its deepest exit is its output.
`exit_head` "convolutional" is ScaleFL's exit (git-disl/scale-fl@6da8f8c, models/resnet.py `Classifier`).
It stacks `exit_layers` 3x3 convolutions without bias, each with batch norm and ReLU, then average pooling and a linear layer.
"bottleneck" is DepthFL's head from the first author's Flower baseline (adap/flower, baselines/depthfl, resnet.py).
It gates the block output with an attention map (a SepConv, batch norm, ReLU, resize and sigmoid).
A chain of stride-2 SepConvs then reaches the last block's width, followed by average pooling and a linear layer.
Adaptation: the attention map is resized to the block output's size, where the baseline doubles it, because series images can have odd sizes.
`inference` "last" scores the deepest output; "ensemble" averages the logits of every exit and the final classifier, as DepthFL does.
"confident" is ScaleFL's adaptive inference (Algorithm 4, after MSDNet).
Each sample takes the first exit whose top softmax probability reaches `exit_threshold`, and the deepest output otherwise.
Adaptation: one threshold for every exit; MSDNet and the ScaleFL code tune one per exit on validation data to meet a compute budget, which is not done here.
Every exit is still computed, so the option changes the scores, not the compute.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from torch import Tensor, nn

from kairots.limits import Range, check
from kairots.models.base import Model, Sliceable


class CNN(Model, Sliceable):
    GROUP = "Convolutional > Over time"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "CNN"
        head: str = "Classification"
        input_length: int = 96
        input_channels: int = 7
        num_classes: int = 2
        hidden_sizes: tuple[int, ...] = (64, 128, 256, 512)
        exits: tuple[int, ...] = ()
        exit_head: Literal["convolutional", "bottleneck"] = "convolutional"
        exit_layers: Annotated[int, Range(low=1)] = 3
        depth: int = 0
        inference: Literal["last", "ensemble", "confident"] = "last"
        # Top softmax probability at which a sample leaves at an exit ("confident").
        exit_threshold: Annotated[float, Range(low=0, high=1, low_open=True)] = 0.9

        def __post_init__(self) -> None:
            if not self.hidden_sizes or min(self.hidden_sizes) < 1:
                raise ValueError("CNN needs at least one positive hidden size")
            if list(self.exits) != sorted(set(self.exits)) or any(
                not 0 <= index < len(self.hidden_sizes) - 1 for index in self.exits
            ):
                raise ValueError(
                    "CNN exits are increasing block indices before the last block"
                )
            if not 0 <= self.depth <= len(self.hidden_sizes):
                raise ValueError("CNN depth is 0 (all blocks) up to the block count")
            if (
                self.depth
                and self.depth < len(self.hidden_sizes)
                and (self.depth - 1 not in self.exits)
            ):
                raise ValueError("a cut CNN must end at an exit")
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        widths = (1, *config.hidden_sizes)
        depth = config.depth or len(config.hidden_sizes)
        self.blocks = nn.ModuleList(
            _Block(
                channels=channels,
                width=width,
                pool=index < len(config.hidden_sizes) - 1,
            )
            for index, (channels, width) in enumerate(zip(widths, widths[1:]))
            if index < depth
        )
        if config.exits:
            self.exits = nn.ModuleDict(
                {
                    str(index): (
                        _ConvolutionalExit(
                            width=config.hidden_sizes[index],
                            layers=config.exit_layers,
                            classes=config.num_classes,
                        )
                        if config.exit_head == "convolutional"
                        else _BottleneckExit(
                            widths=config.hidden_sizes[index:],
                            classes=config.num_classes,
                        )
                    )
                    for index in config.exits
                    if index < depth
                }
            )
        if depth == len(config.hidden_sizes):
            self.classifier = nn.Linear(config.hidden_sizes[-1], config.num_classes)
            nn.init.zeros_(self.classifier.bias)

    def exit_scores(self, *, batch_x: Tensor) -> list[Tensor]:
        """Class logits of every exit this model holds, shallow to deep, then of the final classifier if it has one."""
        features = batch_x.unsqueeze(1)
        scores = []
        for index, block in enumerate(self.blocks):
            features = block(features)
            if self.config.exits and str(index) in self.exits:
                scores.append(self.exits[str(index)](features))
        if hasattr(self, "classifier"):
            scores.append(self.classifier(features.mean(dim=(2, 3))))
        return scores

    def classification(self, *, batch_x: Tensor) -> Tensor:
        if not self.config.exits:
            features = batch_x.unsqueeze(1)
            for block in self.blocks:
                features = block(features)
            return self.classifier(features.mean(dim=(2, 3)))
        scores = self.exit_scores(batch_x=batch_x)
        if self.config.inference == "ensemble":
            return torch.stack(scores).mean(dim=0)
        if self.config.inference == "confident":
            # From the deepest exit back, so the first confident exit wins.
            chosen = scores[-1]
            for score in reversed(scores[:-1]):
                confident = score.softmax(dim=-1).amax(dim=-1) >= (
                    self.config.exit_threshold
                )
                chosen = torch.where(confident.unsqueeze(-1), score, chosen)
            return chosen
        return scores[-1]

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
        if parts[-1] == "num_batches_tracked":
            return {}
        if parts[0] == "exits":
            return _exit_layout(
                parts=parts,
                sizes=sizes,
                index=int(parts[1]),
                head=self.config.exit_head,
            )
        if parts[0] != "blocks":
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


class _ConvolutionalExit(nn.Module):
    """ScaleFL's exit classifier: `layers` x (3x3 convolution, batch norm, ReLU), average pooling, linear."""

    def __init__(self, *, width: int, layers: int, classes: int) -> None:
        super().__init__()
        self.convolutions = nn.ModuleList(
            nn.Conv2d(width, width, 3, 1, 1, bias=False) for _ in range(layers)
        )
        self.norms = nn.ModuleList(
            nn.BatchNorm2d(width, momentum=None) for _ in range(layers)
        )
        self.classifier = nn.Linear(width, classes)

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        for convolution, norm in zip(self.convolutions, self.norms, strict=True):
            values = nn.functional.relu(norm(convolution(values)))
        return self.classifier(values.mean(dim=(2, 3)))


class _SeparableConvolution(nn.Module):
    """DepthFL baseline `SepConv`: depthwise 3x3 (stride 2), pointwise, BN, ReLU, depthwise 3x3, pointwise, BN, ReLU."""

    def __init__(self, *, channels: int, width: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, 3, 2, 1, groups=channels, bias=False
        )
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(channels, momentum=None)
        self.second_depthwise = nn.Conv2d(
            channels, channels, 3, 1, 1, groups=channels, bias=False
        )
        self.second_pointwise = nn.Conv2d(channels, width, 1, bias=False)
        self.second_norm = nn.BatchNorm2d(width, momentum=None)

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        values = nn.functional.relu(self.norm(self.pointwise(self.depthwise(values))))
        return nn.functional.relu(
            self.second_norm(self.second_pointwise(self.second_depthwise(values)))
        )


class _BottleneckExit(nn.Module):
    """DepthFL's bottleneck classifier after a block of width `widths[0]`; the chain ends at `widths[-1]`."""

    def __init__(self, *, widths: tuple[int, ...], classes: int) -> None:
        super().__init__()
        self.attention = _SeparableConvolution(channels=widths[0], width=widths[0])
        self.attention_norm = nn.BatchNorm2d(widths[0], momentum=None)
        self.chain = nn.ModuleList(
            _SeparableConvolution(channels=channels, width=width)
            for channels, width in zip(widths, widths[1:])
        )
        self.classifier = nn.Linear(widths[-1], classes)

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        gate = nn.functional.relu(self.attention_norm(self.attention(values)))
        gate = torch.sigmoid(
            nn.functional.interpolate(
                gate, size=values.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        features = gate * values
        for convolution in self.chain:
            features = convolution(features)
        return self.classifier(features.mean(dim=(2, 3)))


def _exit_layout(
    *, parts: list[str], sizes: tuple[int, ...], index: int, head: str
) -> dict[int, tuple[int, int, str, int]]:
    """{axis: (1, 1, field, width)} of an exit parameter: the block widths it reads or writes."""

    def field(*, block: int) -> tuple[int, int, str, int]:
        return (1, 1, f"hidden/{block}", sizes[block])

    if parts[2] == "classifier":
        last = index if head == "convolutional" else len(sizes) - 1
        return {1: field(block=last)} if parts[-1] == "weight" else {}
    if head == "convolutional":
        layout = {0: field(block=index)}
        if parts[2] == "convolutions":
            layout[1] = field(block=index)
        return layout
    # Bottleneck: the attention SepConv and its norm stay at the block's width;
    # chain link k reads width index + k and writes index + k + 1.
    if parts[2] == "attention_norm":
        return {0: field(block=index)}
    source = index if parts[2] == "attention" else index + int(parts[3])
    target = index if parts[2] == "attention" else source + 1
    leaf = parts[-2]
    if leaf in ("depthwise", "second_depthwise"):
        return {0: field(block=source)}
    if leaf in ("pointwise", "norm"):
        return (
            {0: field(block=source), 1: field(block=source)}
            if leaf == "pointwise"
            else {0: field(block=source)}
        )
    if leaf == "second_pointwise":
        return {0: field(block=target), 1: field(block=source)}
    return {0: field(block=target)}
