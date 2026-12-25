"""Apply flow attention over variate tokens for forecasting.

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

It inverts Flowformer attention over variate tokens for forecasting.
Liu et al., iTransformer (arXiv:2310.06625), Section 5, framework generality.
Pinned author code: thuml/iTransformer@c2426e68ca13f74aaec08045c5c724d8ad328124, `model/iFlowformer.py` and `layers/SelfAttention_Family.py`.

`layers/FlowAttention.py` follows the author's FlowAttention: a sigmoid kernel, row and column normalization, refinement, competition and allocation.
It keeps the additive `1e-6` normalizers and has no attention-probability dropout.
The paper's core iTransformer algorithm omits a final encoder LayerNorm.
The pinned variant applies one (`_encoder_norm`), and KairoTS keeps it.
"""

from dataclasses import dataclass

from torch import nn

from kairots.layers.FlowAttention import FlowAttention
from kairots.layers.InvertedTransformer import InvertedTransformer


class iFlowformer(InvertedTransformer):  # noqa: N801
    GROUP = "Transformer > Variate tokens"
    TASKS = ("Forecasting",)
    COVARIATES = ("past", "calendar")

    @dataclass(kw_only=True)
    class Config(InvertedTransformer.Config):
        """Shared iTransformer forecast settings with the iFlowformer name."""

        name: str = "iFlowformer"
        head: str = "Forecasting"

    def _attention(self, *, config: InvertedTransformer.Config) -> nn.Module:
        return FlowAttention(d_model=config.d_model, heads=config.attention_heads)

    def _encoder_norm(self, *, config: InvertedTransformer.Config) -> nn.Module:
        return nn.LayerNorm(config.d_model)
