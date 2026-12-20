"""Position-wise feed-forward block of a Transformer layer: d_model -> d_ff (`expand`), activation, dropout, d_ff -> d_model (`contract`).

`convolution` uses kernel-1 convolutions on [batch, d_model, length], as TSLib's Transformer, Autoformer and iTransformer layers do.
Otherwise linear layers act on [batch, length, d_model] (Informer, PatchTST); both give the same function, and the convolutions keep TSLib's parameter shapes.
`output_dropout` also drops the contracted output; PatchTST applies its own dropout outside the block instead.
The names `expand` and `contract` are the layer names that `Sliced` reads (conventions.md, Layer names)."""

from typing import Literal

from torch import Tensor, nn
from torch.nn import functional

ACTIVATIONS = {"gelu": functional.gelu, "relu": functional.relu}


class FeedForward(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_ff: int,
        dropout: float,
        activation: Literal["gelu", "relu"] = "gelu",
        convolution: bool = False,
        bias: bool = True,
        output_dropout: bool = True,
    ) -> None:
        super().__init__()
        if convolution:
            self.expand: nn.Module = nn.Conv1d(d_model, d_ff, kernel_size=1, bias=bias)
            self.contract: nn.Module = nn.Conv1d(
                d_ff, d_model, kernel_size=1, bias=bias
            )
        else:
            self.expand = nn.Linear(d_model, d_ff, bias=bias)
            self.contract = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.activation = ACTIVATIONS[activation]
        self.convolution = convolution
        self.output_dropout = output_dropout

    def forward(self, features: Tensor) -> Tensor:  # positional: nn.Module call.
        """[batch, length, d_model] in and out."""
        hidden = features.transpose(1, 2) if self.convolution else features
        hidden = self.contract(self.dropout(self.activation(self.expand(hidden))))
        if self.convolution:
            hidden = hidden.transpose(1, 2)
        return self.dropout(hidden) if self.output_dropout else hidden
