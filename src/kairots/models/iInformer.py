"""Apply sparse attention over variate tokens for forecasting.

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

It inverts Informer ProbSparse attention over variate tokens for forecasting.
Liu et al., iTransformer (arXiv:2310.06625), Section 5, framework generality.
Pinned author code: thuml/iTransformer@c2426e68ca13f74aaec08045c5c724d8ad328124, `model/iInformer.py` and `layers/SelfAttention_Family.py`.

It reuses Informer's noncausal sampled-query attention (`layers/Attention.py`).
The sampling factor defaults to one, from the pinned author runner, since the paper does not give it for this variant.
The paper's core iTransformer algorithm omits a final encoder LayerNorm.
The pinned variant applies one (`_encoder_norm`), and KairoTS keeps it.
"""

from dataclasses import dataclass
from typing import Annotated

from torch import nn

from kairots.layers.Attention import Attention
from kairots.layers.InvertedTransformer import InvertedTransformer
from kairots.limits import Range, check


class iInformer(InvertedTransformer):  # noqa: N801
    GROUP = "Transformer > Variate tokens"
    TASKS = ("Forecasting",)
    COVARIATES = ("past", "calendar")

    @dataclass(kw_only=True)
    class Config(InvertedTransformer.Config):
        """Shared iTransformer forecast settings with the author factor default."""

        name: str = "iInformer"
        head: str = "Forecasting"
        sampling_factor: Annotated[int, Range(low=1)] = 1

        def __post_init__(self) -> None:
            super().__post_init__()
            check(self)

    def _attention(self, *, config: InvertedTransformer.Config) -> nn.Module:
        return Attention(
            d_model=config.d_model,
            heads=config.attention_heads,
            sparse=True,
            sampling_factor=getattr(config, "sampling_factor", 1),
            dropout=config.dropout,
        )

    def _encoder_norm(self, *, config: InvertedTransformer.Config) -> nn.Module:
        return nn.LayerNorm(config.d_model)
