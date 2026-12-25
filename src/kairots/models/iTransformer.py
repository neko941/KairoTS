"""Apply attention over variates to forecast multivariate sequences.

Title: iTransformer: Inverted Transformers Are Effective for Time Series Forecasting
Authors: Liu et al.
Venue: International Conference on Learning Representations, 2024
DOI: none
Preprint: arXiv:2310.06625v4
Code: https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124
ID: 4791
Family: Model > Transformer > Variate tokens
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=JePfAI8fah
Slides: https://cloud.tsinghua.edu.cn/f/36a2ae6c132d44c0bd8c/

Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting", arXiv:2310.06625v4.
It uses inverted variates, noncausal attention, RevIN, and shared horizon projection.
Blocks use the paper's two LayerNorms; no final encoder normalization is added.

Paper to code:

- Each complete variate history becomes one token through a shared linear projection, with no positional embedding (`layers/InvertedEmbedding.py`).
- Optional history calendar marks become extra tokens through the same projection, as in the official forecasting path.
- Full noncausal scaled dot-product attention runs over variate tokens; the head width is `d_model / attention_heads`.
- Each block adds the attention residual and LayerNorm, then the feed-forward residual and LayerNorm (post-normalization).
- Each token is projected to the horizon with shared weights: `[batch, variates, d_model]` to `[batch, output_length, target_channels]`.
- Classification flattens the encoded tokens and projects them to class logits; those parameters exist only in classification runs.
- Parameter shapes do not depend on the variate count.

The classification head serves the EMixup paper's three-model comparison.
The paper's optional variate subsampling during training belongs to the training loop, not this model.
The official code adds a final encoder LayerNorm that the paper does not have, and this model omits it.
"""

from dataclasses import dataclass

from torch import Tensor, nn

from kairots.layers.InvertedTransformer import InvertedTransformer, _Forecasting


class iTransformer(InvertedTransformer):  # noqa: N801
    GROUP = "Transformer > Variate tokens"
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
        hidden = self.encoder_embedding(features=batch_x)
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
