"""iTransformer (Liu et al., ICLR 2024): an inverted Transformer for forecasting and sequence classification.

Reference: thuml/iTransformer@c2426e68ca13f74aaec08045c5c724d8ad328124.
It uses inverted variates, noncausal attention, RevIN, and shared horizon projection.
Blocks use the paper's two LayerNorms; no final encoder normalization is added."""

from dataclasses import dataclass

from torch import Tensor, nn

from kairots.layers.InvertedTransformer import InvertedTransformer, _Forecasting


class iTransformer(InvertedTransformer):  # noqa: N801
    TASKS = ("Forecasting", "Classification")
    COVARIATES = ("past", "calendar")

    @dataclass(kw_only=True)
    class Config(InvertedTransformer.Config):
        """iTransformer model settings."""

        name: str = "iTransformer"
        head: str = "Forecasting"
        num_classes: int = 2

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.head == "Classification" and self.num_classes < 2:
                raise ValueError("iTransformer classification needs at least 2 classes")

    def _head(self, *, config: InvertedTransformer.Config) -> nn.Module:
        assert isinstance(config, iTransformer.Config)
        return _HEADS[config.head](config=config)

    def classification(self, *, batch_x: Tensor) -> Tensor:
        if batch_x.ndim != 3 or tuple(batch_x.shape[1:]) != (
            self.config.input_length,
            self.config.input_channels,
        ):
            raise ValueError("iTransformer classification needs [batch, time, channel]")
        hidden = self.enc_embedding(features=batch_x)
        for layer in self.encoder:
            hidden = layer(features=hidden)
        if self.encoder_norm is not None:
            hidden = self.encoder_norm(hidden)
        return self.head(features=hidden)


class _Classification(nn.Module):
    """Class logits from the flattened variate tokens."""

    def __init__(self, *, config: iTransformer.Config) -> None:
        super().__init__()
        self.projection = nn.Linear(
            config.input_channels * config.d_model, config.num_classes
        )

    def forward(self, *, features: Tensor) -> Tensor:
        return self.projection(features.flatten(start_dim=1))


_HEADS = {"Forecasting": _Forecasting, "Classification": _Classification}
