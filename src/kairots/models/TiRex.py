"""Forecast every series alone from patches with stacked sLSTM blocks, reading missing future patches instead of its own forecasts.

Title: TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning
Authors: Auer et al.
Venue: Conference on Neural Information Processing Systems, 2025
DOI: none
Preprint: arXiv:2505.23719v2
Code: none
ID: 635
Family: Model > Recurrent > xLSTM
Tasks: Forecasting
Pretraining data: Electricity, M4, PeMS, BeijingAirQuality, ILI, other public datasets and synthetic series (paper, appendix tables)

Written from the paper only; the released code and weights carry their own licence and were not read.

- Every series is scaled by its own mean and standard deviation, over the values the model may see.
- Patches of `patch_length` steps, padded on the left with missing values, and a presence mask pass one residual projection to `d_model`.
- `encoder_layers` blocks of RMSNorm, sLSTM and SwiGLU, then an RMSNorm (`layers/xLSTMLargeBlock.py`).
- A residual projection maps each token to `num_quantiles` levels of the patch after it, in the scale of the series.
- `rollout` "masked" reads the whole horizon as missing patches in one pass.
  "autoregressive" is the paper's ablation: it feeds the median of each patch back as input.
  The paper does not name the value fed back.
- `mlstm_at` names the blocks that use mLSTM instead of sLSTM (paper Table 3); the paper does not give their positions in the mixed stacks.

`d_ff` is the hidden width of the two residual projections.
Together with a SwiGLU width of 8/3 of `d_model` it gives the paper's 35 million parameters; a SwiGLU of width 2048 would give 47 million.
In training mode the model takes a whole series and returns the levels of every patch but the first.
`learners/ContiguousPatchMasking.py` builds that series and its targets.
The transformer variant and the resampling of training corpora are not included, because the paper gives too few details.
"""

from dataclasses import dataclass

from kairots.layers.NextPatchForecaster import NextPatchForecaster


class TiRex(NextPatchForecaster):
    GROUP = "Recurrent > xLSTM"
    TASKS = ("ProbabilisticForecasting",)
    REQUIRES = {"learner.name": ("ContiguousPatchMasking",)}

    @dataclass(kw_only=True)
    class Config(NextPatchForecaster.Config):
        name: str = "TiRex"
