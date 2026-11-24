# iTransformer

This page documents KairoTS's forecasting and sequence-classification heads for the iTransformer architecture.

## Sources

- Liu et al. wrote the paper below.
  [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625).
  Source: ICLR 2024, arXiv v4.
- The official repository is linked below.
  [thuml/iTransformer at commit c2426e68](https://github.com/thuml/iTransformer/tree/c2426e68ca13f74aaec08045c5c724d8ad328124).
- The paper/code discrepancy is documented in the source notes.
  [iTransformer source notes](../../explanation/notes.md#itransformer-source-notes).

## Paper-to-code map

| Paper operation | KairoTS implementation | Shape or convention | Check |
|---|---|---|---|
| Embed every complete variate history with a shared linear projection | `layers/InvertedEmbedding.py`, `layers/InvertedTransformer.py` | `[batch, channels, input_length]` becomes one token per channel, with no positional embedding | `test_itransformer_forecasts_packed_calendar_inputs_and_backpropagates` |
| Append optional time-feature tokens through the same projection | `InvertedEmbedding.forward` | Only historical calendar marks are passed, matching the original forecasting path | Same packed-calendar test |
| Apply full noncausal scaled dot-product attention over variate tokens | `layers/Attention.py`, `layers/InvertedEncoder.py` | Head dimension is `d_model / attention_heads`; the attention mask is absent | Same forward and gradient test |
| Add the attention residual and LayerNorm, then the feed-forward residual and LayerNorm | `InvertedEncoder.forward` | Post-normalization per block; no additional encoder-final LayerNorm, following the paper algorithm | Same forward test |
| Project each token to the forecast horizon with shared weights | `iTransformer.forward` | `[batch, variates, d_model]` maps to `[batch, output_length, target_channels]` | Same packed-calendar test |
| Flatten encoded variate tokens and project to class logits | `iTransformer.classification` | `[batch, variates, d_model]` maps to `[batch, num_classes]` | `test_itransformer_classifies_fixed_length_sequences` |
| Generalize weights to a changed variate count | `iTransformer.Config`, `RevIN` | Channel count changes do not change parameter shapes | `test_itransformer_weights_are_independent_of_variate_count` |

## Scope

The classification head supports the EMixup paper's three-model comparison.
Its parameters are only created for classification runs.

The paper's optional variate-subsampling training procedure belongs to the training loop.
It is outside this forecasting-model component.

The forecasting head accepts packed history and optional calendar marks.
The classification head accepts `[batch, input_length, input_channels]` sequences.
