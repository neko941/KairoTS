# Design notes

## Field limits and shared model blocks

Plain limits on one field live on its annotation (`kairots.limits`): 159 of the 369 hand-written `__post_init__` checks moved there in 0.9.0.
The 210 left relate fields (`d_model % attention_heads`, `label_length < input_length`), depend on another setting, or check each element of a tuple.
A limit on a shared base (`EmbeddingDimensions`, `Dropout`, `EncoderDepth`, the labeled partitions) holds for every subclass.
The schema checks every config it builds.
NaN now fails every bounded field; before, a check like `x < 0` let it through.

Blocks that several models wrote out inline now live in `layers/`.
Each model's weights, outputs and gradients stay bit-identical (`scripts/fingerprint.py`).
The position-wise feed-forward block (`FeedForward`) serves Transformer, Autoformer, Informer, PatchTST and the inverted encoder of the five i-models.
The sinusoid table (`PositionalEmbedding.sinusoid`) serves the positional embedding, fixed calendar tables, PatchTST's `sincos` option and FeDPM.
DLinear and PatchTST split trend and season with `SeriesDecomposition.decompose`, as Autoformer and TimeMixer already did.
The kernel-3 circular token convolution (`DataEmbedding.token_convolution`) serves `DataEmbedding`, TimesNet, Informer (with bias) and TimeKAN's code variant.
TimesNet's forecasting head normalizes with `RevIN`, which ten models already used.

Some blocks stay as they are, because merging them would change results or add more options than it saves:

- Attention: Transformer scales scores by `head**-0.5`, the inverted encoder divides by `head**0.5` and Informer's is ProbSparse, so the rounding differs.
- Normalization: FITS keeps unbiased variance and gradients through the mean (its code), Policy uses `std + eps`, OLSIN and SearchCast work on the last axis.
- Diffusion step embeddings: CSDI concatenates sin and cos, TimeGrad interleaves them and Denoiser uses another frequency grid.
- Residual blocks of FeDPM, CSDI and TimeGrad, and the encoder and decoder layers, differ in structure.
- Classification heads are one line each, sized by their model's config through its head table.
- PiXTime's feed-forward leaves the activation to its layer, and patching is a one-line `unfold`.

## ES-RNN, ETS and FFORMA for M4

`ESRNN` follows Smyl (2020) and the C++ code in M4-methods (method 118).
`ES_RNN.cc` covers Quarterly, Monthly, Daily and Hourly, and `ES_RNN_E.cc` covers Yearly and Weekly.
The `Table4-ESRNN-*` configs copy each frequency's constants from those files.
Where the paper and the code differ, the code wins:
- Weekly is fitted without seasonality (the paper describes a 52-week season).
- Hourly uses standard dilated LSTMs with a cell-state penalty of 1.
- Daily and Weekly keep 114 and 337 input steps (the paper says 112 and 335).
- The loss skips the first window of each series, and the ensemble of specialists adds input noise in its validation pass.
- In the ensemble of specialists only the first network changes its per-series learning rate, as in the code.
The C++ seeds from the clock; `seed` makes runs repeatable instead.
The prediction-interval programs are not ported.
Both models are transductive: they fit one window per series and forecast those same series.
That window ends at the train cut (`TestFold.last_train_window`).
`layers/FittedSeries.py` keys each series by a hash of its values, so the test windows find their fitted forecasts.
One series at a time (`series_batch: 1`, as in the C++) takes about 0.4 s per series per epoch on one CPU core, so a faithful Monthly run is days long.
`series_batch` shares one update across many series: it is much faster, but it takes fewer, averaged steps, so it is no longer the paper's optimization.
`workers` runs the ensemble's repeats in parallel.

`ESRNNBatched` is a KairoTS variant for a run in hours, registered under its own name so that `ESRNN` stays the faithful port.
It is the same model and ensembles, trained on a GPU (`training_device` "auto") with 256 series per update and the mean of their losses.
Measured on the CPU with synthetic Monthly-like series (2026-12-19), one series per update costs about 150 ms per series per epoch.
256 series per update cost about 4 ms.
A faithful Monthly run (48,000 series, 10 epochs, 9 runs) is then about 8 days on one core, and the variant about 5 hours on the CPU, less on a GPU.
The network takes about 256 times fewer updates per epoch, and its settings were not tuned for that: its accuracy against Table 4 is unchecked.
With `series_batch` 1, `batch_loss` "sum" and the CPU it gives `ESRNN`'s forecasts exactly (a test checks it).
`configs/examples/forecasting/M4Monthly-ESRNNBatched.json` is the Monthly config on the variant.
On server 5 (one GPU, 2026-12-20) its smoke run (1 run, 2 epochs) took about 2 minutes of data preparation and 6.5 minutes of training.

`ETS` is a clean-room implementation of Hyndman, Koehler, Snyder and Grose (2002) and Hyndman, Akram and Archibald (2008).
It is written from the papers because the R `forecast` package is GPL-3.
It fits every allowed error, trend, season and damping combination by maximum likelihood and keeps the lowest AICc.
Additive models match statsmodels' `ETSModel`.
Multiplicative seasonal models follow the papers' state space updates, which differ from the Holt-Winters form statsmodels uses.

FFORMA (Montero-Manso et al., 2020) itself is not included.
It needs the nine R `forecast` methods (auto.arima, TBATS, NNETAR and others), 42 `tsfeatures` features and a custom XGBoost objective, all GPL-3 R code.
`FFORMAStyle` is a KairoTS variant in its style, written from the paper only, with no R and no GPL code.
It weighs KairoTS models (Naive, Naive2 and ETS by default; ES-RNN optional) by 20 of the 42 features, computed from their definitions.
The weights come from KairoTS's own boosted trees, trained on each series' held-out last `output_length` points.
As in the paper's objective, they minimize the OWA averaged with softmax weights.
Every member is fitted twice (on the shortened and on the whole series), so with ETS a run costs about two ETS runs.
`configs/examples/forecasting/M4Quarterly-FFORMAStyle.json` runs it on M4 Quarterly; its accuracy against the paper has not been measured.

## Sub-model depth: FjORD, DepthFL, ScaleFL and NeFL

The four papers were read through the maintainer's own-words specs of the published versions (2026-12-19), with the official code where it exists.
The paper is the default wherever paper and code differ.

`Sliced` now lets a leaf cut depth as well as width.
`level_scalars` says what a client's submodel is, and `level_config` builds it; tensors of dropped blocks are neither sent nor returned.
The CNN gained early exits (`exits`, `exit_head`, `depth`, `inference`), the Transformer step sizes and skipped layers (`step_sizes`, `kept_layers`).
Recurrent models gained a `width_layout`, so width strategies slice every gate block at the same hidden positions.
With their defaults all three models are unchanged, and every existing config resolves as before.

FjORD samples the width per mini-batch, as the coauthors' Ordered Dropout notebook does; the paper says "iteration".
Each width keeps its own batch-norm statistics on the server, and the global model is scored with the p = 1 set.
With `distill`, a step below p_max adds T^2 KL(teacher || student) and the teacher's cross-entropy; the paper leaves the exact form at p = p_max open.
The server weights clients by train samples, the paper's WA; the uplink carries that count as a 4-byte scalar.

DepthFL has no official code, and its Algorithm 1 was rebuilt from Eqs. 1-3 and FedDyn.
The first author's Flower baseline (adap/flower, baselines/depthfl) settles four details the paper leaves open.
They are the bottleneck head, a detached KL teacher, the logit-average ensemble and the "consistency rampup" exp(-5 (1 - t / 300)^2) on the KL weight.
FedDyn's h corrects weights and biases only, as that baseline does.
The global model is the KairoTS CNN with a classifier after every block, the paper's ConvNet (hidden 64, 128, 256, 512).

ScaleFL picks each level's depth and width by the paper's search over parameter cost (Eq. 1), with depths at the CNN's exits.
On the default CNN every level below the full one keeps three exits, because the last block holds most of the parameters.
The code's fixed exits and widths are `search` false with `model_rates` and `depths`.
The loss follows Eq. 5, normalized by l (l + 1) and with the KL summed over classes; the code halves the normalization and averages the KL.
The code's late distillation (`distill_after` 0.25) and Scaler (`scale`) are options, off by default.

NeFL takes the code's channel fraction sqrt(gamma), which the spec found settles the paper's open meaning of gamma_W.
Step sizes and batch-norm layers are kept per submodel; LayerNorm is consistent, as the paper sets for ViT.
Depth needs residual blocks, so it runs on the Transformer, whose post-norm residual takes the scaled branch.
The CNN supports NeFL-W only.

`eFD` holds FjORD's two baselines as one strategy, by the maintainer's choice (2026-12-19).
`variant` "eFD" trains one independent model per tier with Federated Dropout's random submodels, and scores the widest tier's model.
`variant` "FjORD+eFD" is FjORD with clients reaching the next tier's width.
A step above the client's own p_max drops a random min(0.25, 1 - p_max / p) of every width.
The paper gives these baselines a few lines, so the per-round redraw of eFD and the per-step dropout of FjORD + eFD are this port's reading.

Not implemented: DepthFL's masked language model and KD-sim study, ScaleFL's adaptive inference and BERT exits.

Handwriting has 150 training samples, so 10 Dirichlet clients hold about 15 each: one batch of 16, one optimizer step per local epoch.
`Sliced` starts the optimizer fresh every round, so a short run takes few steps whatever the optimizer.
With 1 local epoch, 3 rounds are 3 steps and the test loss stays near ln 26 for FedAvg and FjORD alike.
The FjORD-CNN, FjORD-LSTM and eFD-CNN examples therefore train 5 local epochs, as the DepthFL, ScaleFL and NeFL ones do.
FjORD at the single width 1.0, without distillation, mask, Scaler or static norms, gives FedAvg's scores exactly with plain SGD (tested).

## Naive2 and M4 OWA

`M4OWA` divides by the Naive2 sMAPE and MASE that the M4 paper pins, so the `Table4-Naive2-*` configs check `Naive2` against them.
`Naive2` follows the organizers' R code (M4-methods, `Benchmarks and Evaluation.R`).
It tests seasonality with the 90% autocorrelation limit at the seasonal lag and divides out classical multiplicative seasonal figures.
Its forecast is the last adjusted value times the last period's figures.
The method needs each series' whole history, so the configs set `TestFold.pad_input` with an input as long as the longest training series.
Shorter series are padded with NaN at the start, and `Naive2` reads only the finite values.
On the real M4 test sets every frequency scores OWA 1.000 (sMAPE: Yearly 16.342, Quarterly 11.012, Monthly 14.427, Weekly 9.161, Daily 3.045, Hourly 18.383).

## HAR sources and the per-activity split

`HARTH`, `HAR70Plus` and `UCIHAR` keep one client per subject.
Their windows stay in recording order, and a window that crosses an activity boundary is dropped.
`ClassTimeRatio` is the federated example split: inside each subject and activity, the first 80% of windows train and the last 20% test.
One cut across a whole recording would leave the test fold with whatever activity the session ended on, so each activity is cut on its own.
The window just before each cut is dropped because, with overlapping strides, it shares samples with the first test window.
An activity with fewer than two windows stays in train, and the rule has no randomness.
UCI-HAR's own subject folds are ignored there (`ignore_folds`), so each subject holds both train and test.
Whole-subject holdout (`test_subjects`) still works when clients are pooled (`IID` with one client, as CHBMIT's cross-patient configs do).
Under `PerFile`, a held-out subject has test windows only and is scored as an unseen client (the `unseen_` metrics), never trained on.
With `Predefined` the training subjects then have no test windows, so only the unseen population has a test score.
`ClassTimeRatio` also tests the last 20% of each training subject.
Subjects in `validation_subjects` have validation windows only, so under `PerFile` they are excluded.

## FeDPM source notes

`FeDPM` (model and strategy) follows arXiv:2604.04475v1; `LiweiDengDavid/FeDPM` at `9397431` fills what the paper leaves open.
`reference: "paper"` is the default on both components; `reference: "code"` is the official variant where the two differ.

- The paper's objective is SmoothL1 on the de-normalized forecast plus the VQ terms (Sec. 3.4); the official client adds a SmoothL1 on the normalized output.
  The official MuStd network (`mustd`) and its mean and deviation terms exist only in the code, so they need `reference: "code"`.
- The paper's completion score subtracts the largest cosine to another domain's unclustered prototype (Eq. 4).
  The official server subtracts the mean cosine to every prototype of the other domains.
- The paper sends each domain its own memory for the next round (Algorithm 1); the official server sends every domain the first domain's personalized memory.
- The paper's Local Memory ablation keeps each memory local across rounds; the official client reloads the never-aggregated initial memory every round.
- SmoothL1's threshold 0.1, the sample weights of `fedavg`, the zero score of an unused memory and the noise parameterization come from the official code.
- The configs take the paper's batch sizes (Appendix dataset table: 32, 64, 24 and 64), not the official `get_params` sizes (128 and 32 for Electricity).
- The paper selects the round with the lowest average validation loss over clients.
  The configs set `evaluation.selection_average: "client"` for it; the KairoTS default, `"pooled"`, weighs domains by their scored values.
- The official checkpoint rule saves a round when either the validation MSE or MAE improves.
  KairoTS keeps the round with the lowest validation loss, as the paper states.
- Algorithm 1 initializes one memory per domain randomly without saying whether the draws are independent.
  Every domain starts from the same initial memory, as in the official server.
- The few-shot runs keep the first share of each domain's training windows (official `Client.py`).
  The scaler is fitted on the whole training period, as the official data extraction does.
  The official few-shot loader also keeps the last partial batch.
  The official scripts leave Exchange out at horizons 336 and 720 (5%) and 720 (10%), so those horizons have their own configs.
- The official decoder type is read from a key the backbone file never sets, so its runs always use the Transformer decoder.
  The other decoders are kept as options.
- `Table2-FeDPM-OfficialCode` runs the official variant: `reference: "code"` on both components, MuStd, and the `get_params` batch sizes.
  It still selects rounds on the validation loss.

## XLinear source notes

`XLinear` follows the AAAI 2026 paper; `Zaiwen/XLinear` at `8398e65` fills what the paper leaves open.
The ablations are their own models: `XLinearES` (endogenous sequence only) and `XLinearGT` (global tokens only).

- KairoTS puts the targets first and the official loaders put the target last, so the model moves the targets last before its backbone.
- The paper's equations allow several endogenous variables next to exogenous ones; the official code only has one, so that case has no reference.
- Both modes follow the target and channel counts: forecasting every channel is the paper's multivariate forecasting.
- With exogenous inputs the official `XLinear_GT.py` treats every channel as endogenous and scores the last one.
  The paper's GT keeps XLinear's backbone, which is the default; `reference: "code"` is the official variant.
- `activation` is the arXiv supplement's ablation, which has no official code.
- The rate schedule is the paper's formula, `Exponential` with `factor` 0.9 and `hold` 3.
- The official training loop also builds a `OneCycleLR` it never steps.
  It leaves Adam's first beta at 0.95, which the paper does not state, so the configs set `betas` [0.95, 0.999].
  It also runs the first epoch at 1/25 of the rate, which contradicts the paper's formula, so the configs do not.
- The official loaders drop the last short test batch and average validation loss over batches; KairoTS scores every window (see ETT benchmark borders).

The configs in `configs/reproduce/XLinear/` take their settings from the official scripts.
`Table9-*` is the activation ablation of arXiv:2601.09237v1, and `Fig7-Weather` leaves out look-back 96, which is `Table4-Weather`.
Table 3 uses the `CropYield` and `DissolvedOxygen` sources the official repository ships.
The GTD part of Table 7 has no config because KairoTS has no GTD source.
Table 5 has none either: `PeMS` has one row per sensor and step, while the official runs read every sensor as a channel.

## GPU kernels

`src/kairots/kernels` provides optional Triton GPU kernels for `RWKVTS` (`wkv5`) and `CGMambaNet` (`mamba2`) with zero required GPU build dependencies.
When `nvcc`, `ninja`, and a C++ compiler exist, `wkv5` also supports the verbatim upstream `bfloat16` CUDA JIT kernel (`backend="cuda"`).
Both operators fall back to exact pure-PyTorch references on CPU, when GPU backends are absent, or while a dispatch mode such as `FlopCounterMode` is active.

## SegRNN

`SegRNN` defaults to the official `gru` cell, parallel `pmf` decoding, `channel_embedding=True`, and `revin=False`, while supporting `rmf` and `revin=True`.
Its configuration uses full-word parameter names (`segment_length`, `cell`, `decoding`, `channel_embedding`) with a single-layer recurrent block.

## RWKV-TS

`RWKVTS` is scoped to forecasting with channel-independent patched RevIN input and exposes `reference="code"` (default) and `reference="paper"`.
`reference="code"` matches the official pre-norm RWKV-5 blocks and head-shared WKV operator (`encoder_layers=2`, `heads=2`, `dropout=0.0`).
`reference="paper"` selects post-norm blocks with per-channel exponential decay and bonus recurrence, and requires `heads >= 2` and `encoder_layers >= 2`.

## Recurrent baselines

`RNN`, `LSTM`, and `GRU` wrap PyTorch's `nn.RNN`, `nn.LSTM`, and `nn.GRU` with default initialization through `layers/Recurrent.py`.
They read the top layer's final hidden state, concatenating the final forward and backward states when `bidirectional` is enabled.
Inter-layer dropout applies only when `recurrent_layers > 1`, followed by final-state dropout before `self.head` for Forecasting or Classification.

## Whole-series scaling for Fed-TREND

Fed-TREND's official `data.py` standardizes each series with the mean and std of the whole series, test period included.
That leaks the test period into the inputs, and the paper's Table 1 depends on it.
On ETTh2 with DLinear the paper reports 0.144 and the official code gives 0.145.
The official code with train-only statistics gives 0.210, and KairoTS with train-only statistics 0.204.
`data.scaler.whole_series` fits the scaler on every used row, up to the last test target.
It is off by default; only the Fed-TREND Table 1 configs turn it on, because the official code does so.
Results with it on are not comparable to train-only results.

## Sub-model statistics, label mask and Scaler

Each mechanism comes from the method's paper or, where the paper is silent, its official code:

| Method | Static batch normalization | Label mask | Scaler |
|---|---|---|---|
| HeteroFL | paper (sBN) | paper (Masked Cross-Entropy Loss) | paper |
| FedRolex | paper (Sec. 4) | official code (`mask` 1) | paper |
| FedGSE | paper (Sec. VI.B) | paper (Sec. VI.B, Masked Cross-Entropy Loss) | paper (Sec. VI.B) |
| Federated Dropout | neither: off | neither: off | neither: off |
| FjORD, DepthFL, NeFL | none: off | none: off | none: off |
| ScaleFL | none: off | none: off | official code only: `scale`, off |

`Sliced` defaults both to on, and Federated Dropout turns off what its paper lacks.
For static batch normalization, every training client runs the global model on its train windows after each aggregation.
The server takes the sample-weighted mean of their statistics.
The official server reads the clients' data itself; here the clients answer a forward-only query, and both directions are billed.
The label mask applies only to classification.
In training, a client zeroes the logits of labels missing from its train windows.
It marks those classifier rows NaN in its uplink, so the server does not count them as held.
Federated Dropout's paper has neither; set both on only to match the FedRolex code's comparison, which runs it that way.
HeteroFL's reference models ("a" to "e") are FedAvg with sBN and the Masked Cross-Entropy Loss: HeteroFL at a single model rate, not our plain FedAvg.
The Scaler sits on every shrunk linear output, including q, k and v, as in the official code.
On ETTh1 PatchTST with static batch normalization, it costs forecasting accuracy.
HeteroFL scored 0.389 with it and 0.373 without, FedRolex 0.393 and 0.372, against 0.373 for HeteroFL at rate 1 alone.
It stays on as the papers' default; `scale` false is the time-series setting worth comparing.
Federated Dropout chooses neurons per layer; d_model is the residual stream, so it keeps one choice for every layer.

## Sub-model widths with attention heads

A sub-model's d_model is heads * ceil(rate * d_model / heads), so every head keeps ceil(rate * head width) positions.
It equals ceil(rate * d_model) whenever that divides into the heads, as in HeteroFL's own Transformer; otherwise the rate was refused before.

## FedGSE gray areas

FedGSE (IEEE TMC 2026) applies to classification because its pseudo labels and masked cross-entropy use class labels.
The maintainer resolved four implementation questions on 2026-12-03.

- Use the global model to label and score similar data before a client has uploaded its first model (Fig. 1 and Algorithm 4).
- Draw 128 samples from the public pool as input to Algorithm 1 or 2 (Table III).
- Send the elementwise product of the global model and the binary mask, w ⊙ M (Sec. IV.C).
- Use a configurable exponent `p` for the Scaler factor 1/r^(p-1), with default 2 (Sec. VI.B).

FedGSE uses `Masked` to zero pruned weights before the full-shape forward pass and upload only the selected parameter positions.
The server expands the last client upload with zeros for pseudo-label inference and keeps the global values for unselected positions during aggregation.
Algorithm 1 can return an empty sample set for SPL, and the paper leaves the resulting mask selection unspecified.
KairoTS raises an error when SPL retains no samples because the paper gives no mask-selection rule for this case.
KairoTS also raises when the public pool contains fewer samples than the configured draw size of 128 because the paper gives no rule for a smaller pool.
The client pool rounds each client's sample quota without bias to preserve the requested fraction in expectation.
Global batch-normalization refresh merges client statistics by batch count, giving the same cumulative average as querying clients sequentially.
The InsectWingbeat comparison uses the [archive's equal-length release](https://zenodo.org/records/21871184) with 20 steps and 200 channels.
InsectWingbeat data rows use lowercase spellings of the class names in the header.
The UEA reader preserves the sample lengths in raw files.

## FedTREND reproduce configs

The Table 1 configs use `reference: "code"`.
With the paper's synthetic-data learning rate (3e-4) the synthetic series stay near their random start, and Fed-TREND matches FedAvg.
The official code learns them at 0.1; its client synthetic data carry most of the gain over FedAvg.
ETTh1 and ETTh2 use the first 14,400 rows, as the paper's statistics table and the authors' data files do.

## FedPAQ

FedPAQ samples a fixed number of clients when `strategy.participants` is set.
Each selected client starts from the global model and runs `strategy.local_steps` mini-batch SGD updates.
The mini-batches sample local windows with replacement.
The algorithm uses plain SGD with a constant learning rate.
Configs that omit both strategy fields keep their epoch and participation ratio settings.
The paper leaves the wire bit layout and the handling of model buffers unspecified.
KairoTS defines the encoding and quantizes all model state as floats, including integer buffers.

## Adaptive conformal inference

ACI evaluates a single client with one scalar response and immediate feedback.
Use `output_length=1` and `offset_length=0`.
The frozen forecaster's validation residuals seed the score history.
Each test score enters the history after its target is revealed.
The history grows by default.
A positive `evaluation.calibration_window` retains only the most recent scores.
It eventually replaces the validation scores.
The paper leaves the general calibration window to the application.

`evaluation.score="absolute"` uses absolute residuals around a point forecast.
`evaluation.score="cqr"` requires the model's quantile grid to contain `miscoverage/2` and `1-miscoverage/2`.
Nineteen equally spaced quantiles meet that requirement at miscoverage 0.1.
The empirical quantile uses rank `ceil(p * n)`.
`update_method="simple"` selects the main update.
`update_method="weighted"` selects the recency-weighted update with a default decay of 0.95.
The paper states a coverage guarantee for the simple update.
Alpha below zero produces the full line.
Alpha at or above one produces the empty set.
Alpha exactly zero uses the maximum calibration score.
The official R code also treats alpha exactly zero as out of range.

The fitted model stays fixed throughout the test stream, and the evaluator reports intervals in scaled units.
The stock experiment refits GARCH(1,1) on a rolling window of 1,250 returns.
The election experiment refits quantile regression after random 75/25 splits.
It uses proprietary 2020 county data ordered by time zone.
Reproducing those experiments requires their data and refit schedules.
The released R code also uses different window and start indices from those printed in the paper.
The original R code serves as a read-only reference.
[original R code](https://github.com/isgibbs/AdaptiveConformal/tree/b7fff0cbd2d3a1e954bc9c426327e355a402d2cd)


## Adaptive aggregation of ACI

AgACI runs a finite, explicit grid of ACI learning rates.
It aggregates lower and upper endpoints with separate BOA learners.
Each BOA learner uses the pinball gradient trick.
The evaluator requires one scalar response immediately after each prediction.
It requires `output_length=1` and `offset_length=0`.
It supports one client and a fixed forecaster.
Held-out validation conformity scores seed the expanding calibration history.
Expert alphas and BOA learners update after each test target is observed.
The config defaults to the gamma grid from the authors' simulation.
The base score may be an ACI point residual or validated CQR score.
The default nonfinite endpoint caps (-1000, +1000) come from that simulation.
The paper leaves endpoint thresholds to each experiment.
The French-price script uses a different lower cap (-100).
Caps replace nonfinite endpoints before aggregation.

Coverage is an empirical stream metric.
The paper leaves a general coverage guarantee for aggregate intervals as future theory.
The paper's 500 ARMA repetitions and rolling random-forest fits remain open reproduction settings.
This implementation follows the BOA update in OPERA 1.2.0.
[AgACI author code](https://github.com/mzaffran/AdaptiveConformalPredictionsTimeSeries/tree/131656fe4c25251bad745f52db3c2d7cb1c24bbb)

## Paper and official-code references

When a published paper and its official code disagree, the paper is followed.
When only a preprint exists, the official code is followed.
A component with disagreements has a `reference` setting (`"paper"` or `"code"`).
Its default follows that rule.
Code-derived behavior is commented `official code:` when the paper is silent.
It is commented `paper vs code:` when the paper and code differ.
Reproduction configs whose table numbers came from the code set `reference: "code"`.

TimeKAN (ICLR 2025) defaults to the paper.
It uses one tanh before the Chebyshev basis; the code applies two.
Its level embedding is Linear; the code uses a kernel-3 circular convolution.
Padding before pooling is unspecified.
Paper mode therefore accepts only input lengths that the pooling divides.
The code supplies the frequency-upsampling scale and per-level RevIN with affine.
It also supplies the kernel-3 depthwise convolution and two-layer output projection.
The paper does not state these settings.
The paper calls the upsampling lossless.
The code's `length / target_length` factor shrinks it.
Code mode matches the official forward exactly.
Table 1 configs use the per-horizon script settings, Adam and a one-cycle schedule.
The schedule has a 0.2 warm-up.

## Federated mixture of experts

MoEFL is Zec et al., arXiv:2010.02056, a preprint, so it defaults to the official code.
It is classification only, as the paper defines it.
FedAvg runs on the opt-in clients for all rounds but the last.
In the last round, each client fine-tunes a specialist from the global model.
It trains the specialist against the frozen global expert with an input-conditioned gate.
The gate uses the expert architecture with one sigmoid output.
Clients send nothing back.
The code mixes the experts' log-probabilities and trains with NLL.
Paper mode mixes their softmax outputs (`reference: "paper"` scores `log(h p_s + (1 - h) p_g)`).
Early stopping follows the code: validation runs every 5 epochs.
It uses 10 checks of patience and an absolute 0.01 improvement.
The code keeps an aliased `state_dict()`, so it returns the last weights.
Paper mode restores the best validated weights.
The paper returns the best FedAvg model by validation before mixing.
Here, the mixture round uses that round's global model.
The `personal_model` strategy hook builds the mixture for personalization scoring.
Before a client trains one, both experts hold the global model.
That model scores exactly as the global model.

Fed-TREND is Yuan et al., arXiv:2411.15716, a preprint.
It defaults to the official code, which the authors call "draft code".
Every 10 rounds, the server builds `D_ct` by trajectory matching (MTT).
It uses the clients' uploaded models and sends `D_ct` to each client once.
This billed tensor is a downlink.
Clients mix its pairs into their local batches.
The server builds `D_gt` on the aggregated global models.
It fine-tunes the aggregated model on `D_gt`.
Each synthetic sample is one univariate series of `input_length + output_length` steps.
The strategy accepts only univariate clients (`RowConcat`, `Collection`).
These match the paper's one-variable devices.
Where paper and code differ, `reference: "paper"` selects the paper behavior.
The code masks aggregated client updates by each client's running sign frequency.
The threshold is 0.3, and the code averages updates unweighted.
The paper averages updates with sample weights.
It masks only the `D_ct` distance when an update's sign differs from the previous round's.
The code matches `D_ct` over a one-round segment.
The paper matches it over the `L_ct`-round segment.
The code learns the synthetic series with Adam at 0.1 (inner rate 3e-4).
The paper states Adam at 3e-4.
The code refines the global model during the 8 rounds after each `D_gt` construction.
The paper refines it in every round.
Both modes use code-specified distances, soft labels (0.2) and inner steps (20).
Both modes use `|D_gt|` of one series per client.
The paper does not state these settings.
The server applies the code's update mask to uploaded models.
The uplink is therefore the FedAvg model.
This requires the `setup` hook.
The hook gives the strategy the model config and window lengths before round 0.
The official data loader z-scores each channel over its whole length, including test data.
It has no validation split.
KairoTS fits the scaler on the train rows, so it does not reproduce that leak.

Text reasoning lives beside the tensor runtime in `kairots.reasoning`.
Run it with `python -m kairots reason --config FILE`.
`scripts/smoke.py` skips these configs because they serve an LLM with vLLM (`vllm` extra).
`LLM` answers one benchmark with one model and scores it as the benchmark's official code does.
Each seed is one full pass with its own metrics.
TSRBench (Yu et al., arXiv:2601.18744, ICML 2026) has 4,125 multiple-choice questions in 15 tasks and no training split.
Its prompts and scoring follow the official open-source text script.
The answer must be a JSON object with `reasoning` and `answer`.
A response that does not parse is skipped, as in the official evaluation.
Perception and numerical-reasoning rows lack fields the official script expects, so their prompts are adapted.
The module docstring lists these adaptations.
TSQA (ChatTime, Wang et al., arXiv:2412.11376, AAAI 2025) has 48,000 synthetic questions on trend, volatility, seasonality and outliers.
ChatTime fine-tuned on 25,600 of them and tested on the other 22,400.
KairoTS recovers that split by matching the released fine-tuning file against the question CSV.
Prompts, the 8-sample majority vote and the accuracy table follow ChatTime's code and Table 6.

## One-shot ridge statistics

MAE supports both loss and metric roles through the same masked absolute-error sum.
On finite targets, its batch loss and gradient match PyTorch L1 loss.
Metric accumulation remains separate from fitting.
A loss call therefore retains no batch graph.

FedRidge implements the non-private fixed-regularization protocol of arXiv:2601.08216v1, Algorithm 1.
It also implements the shared random projection extension.
Clients upload the packed symmetric Gram and feature-target moment, never a locally fitted model.
The server sums statistics and applies regularization once, solves with Cholesky, and broadcasts the fitted weights.
The fixed zero intercept is known locally.
Fitting always minimizes squared error plus ridge; a chosen MAE evaluation score does not change that objective.
A generic post-aggregation `broadcast` hook accounts for this message after the solution exists.
Ordinary iterative strategies keep their existing pre-update downlink.
A sufficient-statistic client has no local training loss to log, so an absent value is recorded as null.

Channels are observations of the same temporal linear map, with each horizon an independent response.
Nonlinear models, covariate-packed tasks, augmentation and continual training are refused.
Statistics, the wire and the solve use float32; the paper states no precision.
The upload is the Gram's upper triangle plus the moment.
That is d(d+1)/2 + d values per output (Theorem 4).
The server solves by Cholesky (Remark 5).
The broadcast model is the weight alone: the paper's model has no intercept, and the Linear bias stays fixed at zero.
Above 1000 features, the shared Gaussian projection uses 40% of the original dimension.
This approximates unprojected ridge.
Private fusion, cross-validation and kernel features are separate paper extensions outside this implementation.

## Informer source choices

Informer follows Zhou et al.'s paper.
Its title is *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*.
The paper is arXiv:2012.07436v3.
Its full-history three-layer encoder and last-quarter one-layer replica have independent weights.
Two decoder layers use masked ProbSparse self-attention and full cross-attention.
Timestamp embeddings are learned categorical tables.
These rules differ from the single encoder, continuous calendar projection and sparse cross-attention in the TSLib port.

The printed positional formula's index range exceeds the embedding width.
The cited Transformer and original author implementation define the selected encoding.
It uses window-local positions, base 10,000 and zero-based sine/cosine pairs.
The cited Transformer specifies concatenating heads at each position.
The historical author revision `257967ed9cdef9b4139476d9cb7fdb3f41525e97` directly reshapes a head-first context.
That reshape mixes positions.
The dense-attention oracle guards this.
Distillation convolution preserves length before stride-two pooling, matching the paper's halving rule.
The historical revision's padding expands length instead.
Replica cropping follows the paper's last quarter rather than the historical stack's enumerated last-half crop.
Unsampled dot products are zero in the paper's sparsity measure, including the all-negative sampled-score case.

The pinned original author implementation supplies omitted projection biases and initialization.
It also supplies calendar vocabulary and normalization settings.
Sparse sampling remains stochastic during evaluation.
Comparisons that vary future values or marks reset the sampling seed to isolate the changed input.

The native 96-to-96 ETTh1 sanity case is not a published-result reproduction.
The paper's ETTh1 tables have no horizon-96 cell.
Its main and appendix split descriptions disagree.
A runnable adapter and equation tests alone do not establish agreement with a paper's reported results.

## Readable setting names

Window lengths use `*_length`.
DLinear uses `moving_average_kernel`.
TimesNet uses `encoder_layers`, `num_inception_kernels` and its paper symbol `k`.
Model feature dimensions use `*_dimension`.
Config files and CLI flags use these same names.
Old abbreviated keys are rejected with the usual unknown-field diagnostic.
Parameter and buffer keys remain unchanged so saved weights retain their format.
Internal round, operation and loss-function bindings also use full words.
Persisted result/resume keys such as `current_iter` and `accepted_ops` retain their spelling.
This naming pass does not rewrite stored runs.

## Explicit missing-value handling

Standard scaling rejects missing observations before split filtering and fits only training rows.
This prevents a missing validation or test value from disappearing through window exclusion.
Masked handling is an explicit choice.
It preserves NaNs and the previous missing-aware statistics for mask-reading models.
Irregular sources declare this requirement, so omission fills the mode and explicit conflicts fail.

Design choices and differences from published papers and original repositories.
TSLib below means the original thuml/Time-Series-Library repository.
The pinned revision is `4e938a1767106324dd753b2a44832bf870a0252e`.
It supplies its own task protocols and model adaptations.
Each model's original paper remains the authority for paper reproduction.

[thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)

## Training-window selection

Ordinary `Offline` training selects the full training split on each update.
`ClassIncremental` selects released label-group examples.
It samples replay before fitting and admits newly released examples afterwards.
Replay state remains in the client checkpoint.
The non-selectable `Continual` base owns period releases and replay.
`ClassIncremental` supplies classification-label grouping and constraints.
The worker calls the schedule's `select` and `commit` methods.
Batching, optimizer handling and strategy-specific fitting remain shared.
Class-period evaluation and release-boundary scaling apply only to schedules declaring `CONTINUAL`.
Explicit `Offline` works for any task without classification-only attributes or reports.


## Class-count allocation

ClassPerClient implements the original PFLlib pat branch at `0169ba7e412c9856a08bb3faefab1e35f538a3c1`.
PFLlib's own allocation is cited in Zhang et al., JMLR2025, arXiv:2312.04992v2.
It does not implement McMahan shards.
The first eligible clients receive each class.
Equal-size splits truncate.
The last selected client receives the remainder.
Unbalanced splits use original bounds.
The lower bound is `int(max(num_per / 10, least_samples / num_classes))`.
The upper bound is exclusive `int(num_per)`.
Here, `least_samples = int(min(40, N / num_clients / 2))`.
The40 comes from original batch10 and train ratio0.75, and does not change the experiment's evaluation split.
An isolated Generator supplies random draws; the original uses global randomness.

Some client/class counts exhaust all class slots before every label is covered.
The original silently stops and drops uncovered samples.
Preparation instead fails on that case, empty clients, invalid random-size ranges and missing sample IDs.
It does not rebalance or change the requested allocation to conceal invalid data.


## Pathological shards

Pathological implements McMahan et al.'s label-sorted equal-shard partition (arXiv:1602.05629v4, Section3).
Its paper setting of100 clients, two shards each and60000 MNIST samples gives300 examples per shard.
Other sizes must still form equal nonempty shards, or preparation fails.
No samples are dropped or repeated.
Ties within a label retain source order, an ordering the paper leaves unconstrained.
An isolated seeded Generator permutes shard IDs.
This is different from PFLlib's pat branch, which assigns classes and splits their examples between eligible clients.


## Extended Dirichlet allocation

ExtendedDirichlet implements the two-level label partition in Li and Lyu, NeurIPS2023 (arXiv:2311.03154v3).
It does not implement their SFL training algorithm.
Paper omissions follow the original author implementation at `5972d5c0692c0f8600711e37630b73ba09efe306`.
See `sim/data/partition.py`.
These settings are coverage divisor5 and balancing below mean client size.
The last eligible client receives the rounding remainder.
The minimum is 10 samples, with unbounded retries.
PFLlib uses divisor2; that change is not adopted.
An isolated default_rng replaces global randomness.

Impossible coverage and minimum sizes, conflicting labels and numerically vanished proportions raise errors.
One client receives all samples without indexing empty cut points.
Materialized rows use sample/step order required by the store rather than the author's final shuffle.
Direct comparisons inject the same Generator into the original function and compare client sample memberships.
Shared labeled operations are a base class, so their source participates in prepared-data keys.


## Objective and score roles

The `metrics/` category contains batch objectives and mergeable scores.
`ROLES` controls whether a component may be selected as a loss or a metric.
`GaussianNLL` owns both roles; its metric result key is `gaussiannll`, replacing `nll`.
`MSE`, `SampleCRPS` and `Return` also support both roles.
Calling an objective does not change its metric accumulators.

## Optimizer components

`learner.optimizer` and `Adapted`'s `evaluation.optimizer` are nested component configs.
Adam retains zero weight decay; SGD retains zero momentum and weight decay by default.
Learning rates stay with their caller, and fused construction is requested only when the PyTorch optimizer supports it.
Ditto's personal SGD and test-time adaptation retain their unfused construction.
Optimizers are unfused by default (`learner.fused_optimizer: false`), as reference code builds them; fused kernels change rounding.
Raw values are stored in float64, and the scaler fits and transforms in float64 before training casts to float32.
That follows scikit-learn's `StandardScaler` in the reference pipelines.
Deterministic CUDA kernels (`runtime.deterministic`) stay on for repeatable runs, although the reference scripts leave them off.

Optimizer-name strings are not accepted.
Saved configs using strings need the equivalent nested object before they can resolve.
Optimizer tensor-state formats are unchanged.

## Continual preprocessing release boundary

The scaler fits on the first round's released examples only.
Training sample indices are sorted before release, matching the worker's window order.
The scaler stays fixed for later rounds and tasks so model coordinates never change.

## TimesNet task identity and positive frequencies

`reconstruct` follows the task's reconstruction contract.
Forecasting always extends the time axis, including equal input and output lengths.
Reconstruction does not extend it.
Existing equal-length forecasting checkpoints lack `head.predict_linear.*`.
They need retraining or explicit initialization of that layer.
Checkpoint parameter names for existing layers are unchanged.

FFT period selection excludes DC by selecting only positive-frequency bins.
`k` must be between one and half the transformed sequence length.
This deliberately corrects TSLib's zero-amplitude DC selection.
That selection can still pick index zero on short or flat inputs.
Cases that select the same positive bins keep the same computation.

For each selected frequency `f`, TimesNet paper Equation 1 specifies period `ceil(T / f)`.
The pinned TSLib implementation uses floor division instead.
KairoTS follows the paper and pads to the paper period before reshaping.
Fixed-weight numerical comparisons against TSLib are invalid when `T / f` is nonintegral.
Its task output shapes remain the reference contract.
A nondivisible length/frequency fixture checks the paper's padded reshape directly.

## R2 channels with missing observations

R2 averages channels with at least one finite target.
Entirely unscored channels are omitted, and no scored channels is an error.
A scored constant-target channel makes the aggregate NaN.
This includes perfect constant predictions because the denominator is zero.
Reports omit non-finite values and retain their finite observation count.

## Fine-tuning and FedBABU

With `evaluation.finetune_epochs > 0`, each seen client fine-tunes a copy of its scored model.
It fine-tunes every parameter on the client's own train windows after the final round.
The copy is scored as `finetuned_*` and discarded.
Fine-tuning traffic is not billed.
Unseen clients are not fine-tuned.
A best-validation round has no `finetuned_*` scores.
`client_model` is refused.

`FedBABU` freezes the head during the rounds and sends and averages only the body, so its billed traffic is the body.
Its source is Oh et al.'s FedBABU paper (ICLR 2022, arXiv:2106.06042v3).
[arXiv:2106.06042v3](https://arxiv.org/abs/2106.06042v3) The original code is at [jhoon-oh/FedBABU](https://github.com/jhoon-oh/FedBABU). Its title is "FedBABU: Toward Enhanced Representation for Federated Image Classification".
The framework's evaluation fine-tunes the whole model.
A paper reproduction must also match the selected fine-tuning scope and budget.
FedBABU needs a head with parameters, which DLinear's forecasting head lacks.

## FML is classification-only

FML distills class probabilities with KL over the class axis, so configuration refuses forecasting.
The meme optimizer's per-parameter state restarts each round.
It keeps its scheduled learning rate.
The private optimizer persists and takes that learning rate.
A client without a `client_model` starts its private model from the server model.
Every client trains every round.

## SCAFFOLD keeps a server control variate

`SCAFFOLD` follows Algorithm 1 of Karimireddy et al. (2020).
It uses unweighted means over selected clients.
The model step uses `global_step_size`.
The control step uses `sum(c_i+ - c_i) / N`.
The server control variate lives on the strategy and is saved with the resume checkpoint.
Each client's control variate lives in `ClientState.extra["control"]`.
Both travel as `control.`-prefixed tensors, so they are billed in each direction.
Per-client downlink tensors that are not the broadcast model travel with the Ray job.
The local steps add `c - c_i` to every parameter's gradient through a hook.
They require plain SGD (`learner.optimizer` `SGD`).
Option `I` takes the gradient at the server model.
It uses the mean of the per-batch gradients over one pass.
Control variates cover parameters, so a model with buffers (batch norm) is refused.
Option `II` divides the local displacement by the update's summed step sizes.
This is `K * lr` under a constant rate.
It stays finite under a schedule that restarts each round.

## APFL mixes parameters

`APFL` follows Algorithm 1 and eq. alpha_gd of Deng et al. (2020).
Each batch steps `w` and `v` from the parameters before the step.
`v`'s gradient is taken through the mixed parameters `alpha * v + (1 - alpha) * w`.
It therefore carries the factor `alpha`.
The paper's formulas are kept despite three differences in the official FedTorch code.
The code mixes model outputs rather than parameters.
It adds `0.02 * alpha` to the `alpha` gradient.
It computes that gradient from `alpha * grad(v) + (1 - alpha) * grad(w)`.
`APFL` takes unspecified choices from that code.
`alpha` moves once per round, on the first local step.
It is clipped to [0, 1].
`v` starts from the global model.
The global model steps with `learner.optimizer`; `v` and `alpha` take plain SGD steps at the learner's learning rate.
The paper's 1% learning-rate decay per step is not applied.
The personal state lives in `ClientState.extra` (`personal`, `alpha`); a model with buffers is refused.

## Loss landscape pools scored positions

Loss surface and Hessian calculations weight each batch loss by its finite target count, then divide by the total count.
This matches `Frozen` evaluation when batches contain different numbers of scored values.
This includes batches with masked targets.

## Ditto and personal models

`Personalized` keeps each client's personal model in `ClientState.extra["personal"]`.
`client_parameters` makes evaluation score that model.
`Ditto` uses personal SGD with `mu * (personal - global)`.
This is written as the loss term `mu / 2 * ||personal - global||^2`.
It then applies the usual global update.
The objective comes from Li et al.'s Ditto paper (ICML 2021, arXiv:2012.04221v3).
[arXiv:2012.04221v3](https://arxiv.org/abs/2012.04221v3) Its title is "Ditto: Fair and Robust Federated Learning Through Personalization".
See Section 3 and Algorithm 1.

The current personal-before-global execution order is a framework choice.
This citation alone does not establish full paper-protocol equivalence.
Every personal model starts from the initial global model.
The `Traditional` family now owns the sample-weighted mean; `FedAvg` only names it.
Configs list only non-default values for `model`, `learner`, `strategy` and `runtime`.
This lets components be swapped.
`task`, `data` and `evaluation` stay fully spelled out because they define the benchmark protocol.

## LocalOnly and Centralized; per-client parameters

`LocalOnly` is a standard baseline under `NonFederated`.
It starts every client from the same initial model, keeps it in `ClientState.model_state` and sends nothing.
`Centralized` is a standard baseline under `Traditional`.
It runs one job per round on the pooled train windows of all clients.
The job is a message from the server to itself and bills 0 bytes.
Pooled batches, each from one client, are shuffled together.
Evaluation scores each client with the global parameters overlaid by its `model_state`.
Personalized methods also use this hook.
CLI overrides now edit the file's values, so `--strategy.name X` resolves X's own defaults.

## Anomaly detection follows TSLib; TSLib is the main reference

TSLib is the main reference for task protocols, loaders and models.
Anomaly detection ports `exp_anomaly_detection`.
It reconstructs windows of 100 steps and scores each step by channel-mean squared error.
It sets the threshold at the `100 - anomaly_ratio` percentile of calibration scores.
It reports point-wise `F1` and point-adjusted `AdjustedF1` separately.
SMD is federated, with one client per machine.
Each machine calibrates its own threshold.
Validation is held out from training; TSLib also trains on it.
By default, the threshold comes from validation scores.
`calibration="train"` uses train scores when no validation split exists.
TSLib pools train scores with unlabeled test scores.
This makes the threshold depend on test data.
Recent anomaly-benchmark reviews count this as test-set leakage.
`calibration= "train_test"` retains this behavior for comparison with TSLib.

`SMDAll` concatenates the 28 pinned OmniAnomaly machines in the author loader's order.
It puts all training rows first, then all test rows, into one series.
This supports the TimesNet paper's centralized SMD experiment; `SMDGroup1` remains the eight-client federated example.
`TimesNet/Table5-TimesNet.json` reproduces the author loader's overlapping train/validation population.
It also reproduces its train-plus-test threshold.
`SMDAll-TimesNet-Paper.json` uses held-out training windows and the paper's validation-only threshold.
Both retain 100-step nonoverlapping windows and the 0.5% threshold ratio.
They also use TimesNet dimensions, Adam, 10 epochs and the pinned author schedule.
The validation-only run is the leakage-free comparison.
The historical run is labeled separately because its threshold includes test scores.
With pinned settings and seed 2021, the historical run scores AdjustedF1 0.857903.
Published TimesNet SMD scores 0.8581.
The validation-only run scores 0.823999.
It is a separate leakage-free benchmark, not a paper-number comparison.
The run uses all 28 machines, with 708,405 training and 708,420 test rows.
Historical train/validation/test windows number 7,084/1,416/7,084.
Paper-clean windows number 5,667/1,416/7,084.
The difference between the two protocols is expected because their threshold populations differ.
Do not merge their scores.

The source carries `fold` and per-step `label` columns.
The store appends the label as a final, unscaled column.
The evaluation protocol receives every split for calibration.
Sources may declare `TASKS` (SMD: anomaly detection only).
`Standard` now keeps scale 1 on constant channels, as scikit-learn does (store format 3).

## Imputation scores hidden positions only

`Imputation` reads target windows (`input_length = 0`, `output_length = L`).
It hides a random `mask_ratio` of the observed values.
The model sees the window with hidden and natively missing values set to 0.
The target holds the true value where hidden and NaN elsewhere.
Every loss and metric treats a non-finite target as unscored.
This convention covers masks without changing signatures.
Tasks declare `HEAD` (the model head they need) and `RECONSTRUCTS` (the model input is the target window).
Scoring masks restart from the task seed for every client and evaluation.

The masked MSE divides a sum by a count instead of calling `mse_loss`.
Forecasting training is unchanged, with identical R2.
The pooled MSE moved by about 1e-7 relative.
The DLinear reference is now 0.24636848270893097.

## Classification uses panel data

A panel source (`Panel`, e.g. `UEA/BasicMotions`) yields one row per sample and step.
`IID` deals whole samples to clients.
`Predefined` keeps the archive's official train/test folds.
It draws a stratified validation set from train.
The store keeps panel clients as `[samples, steps, channels]`, and a window is `(sample, label)`.
The task supplies the default loss and metrics (`Classification`: `CrossEntropy`, `Accuracy`).
Data fills model shape fields (`input_length`, `num_classes`, `head`, ...) only when the model's `Config` declares them.
The best checkpoint minimizes the validation loss (`<scoring>_val_pooled_<loss>`), so it follows the task's loss.

UEA's own site rejects scripted downloads (HTTP 401).
The aeon and sktime repositories ship byte-identical copies, pinned by sha256.

## Where repository rules live

Repository rules live where they are used.
People should read `docs/contributing.md` and `docs/reference/conventions.md`.
Source checks run in `scripts/check_style.py`.

## Raw data is downloaded into the repo

Each source lists raw files as `RemoteFile`s.
Each entry has a path, mirrors, sha256 and optional archive extraction.
`data/download.py` is the only download code.
Files land in `datasets/<Family>/raw/` and are never modified.
Prepared data goes to `datasets/<Family>/prepared/<data_key>/`.
Split windows are stored as `[first, last]` start ranges in `summary.json`.
Positions are derivable from the config.

## Naming rules are written down and checked

`reference/conventions.md` holds the rules.
`scripts/check_style.py` enforces them.
N2 requires a PascalCase file to define its class, so `composite.py` became `Composite.py`.
W1 requires one spelling per word, such as "directory".

## Metrics declare where they apply

Metrics and losses declare `TASKS` and `NEEDS`; metrics also declare `DIRECTION`, and may declare `PHASES`.
`Experiment` rejects an incompatible choice before any data is prepared.
Evaluation selects metrics per phase (`evaluation.metrics = {"validation": [...], "test": [...]}`).
`"train"` scores the frozen global model on train windows.

R2 is test-only (`PHASES = ("test",)`), so it is reported but never drives model selection or checkpointing.

## Prepared data lives in a Parquet store

Raw files are read once into `datasets/<Source>/<data_key>/`; splits and scalers are cached under `splits/<split_key>/`.
Both keys hash their inputs, so a changed config or raw file gives a new directory instead of rewriting one.
Workers receive a small `ClientRecord` and read only the clients they train.

## Gossip runs on the driver after local training

After local training, `Strategy.exchange` mixes the returned client models once with Metropolis weights.
It mixes them before they are stored.
Each directed edge is one billed `Message` carrying the sender's full model.
This is reported as `peer_bytes`; downlink and uplink stay 0.
The topology is built over the selected clients only.

## Families combine; clashes fail at import

KairoTS lists the hooks a family may own (`strategies/base.HOOKS`).
A class fails at import if both parent families override a hook.
It must define that hook itself.
The local objective is its own family, `Proximal`, so FedProx and DFedProx share it.
FedProx anchors on the downlinked global model.
KairoTS anchors on the model the client starts the round from.
For FedProx, that is the same global model.
For DFedProx, it is the client's mixed model.
`DFedProx` is a framework composition of gossip and the FedProx penalty, rather than a standalone paper benchmark.
The penalty's source is Li et al.'s FedProx paper (MLSys 2020, arXiv:1812.06127).
[arXiv:1812.06127](https://arxiv.org/abs/1812.06127) Its title is "Federated Optimization in Heterogeneous Networks".

## Naive is a model, not a learner

TSLib's `Naive2`/persistence baselines live beside the models.
KairoTS keeps `Naive` as a parameter-free model (`TASKS = ("Forecasting",)`).
It is checked like sources and metrics.
KairoTS pairs it with the `Stateless` learner (no optimizer, 0 epochs).
The round flow, evaluation and artifacts are unchanged.
No bytes are billed.

## Augmentation is per batch, not once at load

TSLib applies `run_augmentation_single` once when the dataset is built.
The same noisy copy is reused every epoch.
KairoTS augments each training batch in the worker with the job's seeded generator.
This gives fresh noise per round and deterministic results per seed.
Serial and Ray produce identical results.
Inputs only, as TSLib (`data_x`, not `data_y`).
Prepared data and store keys do not depend on it.

## Schedulers span the run or each round

A schedule spans the run by default (`span` "run").
Each client's scheduler steps after its local update.
Its state travels in `ClientState.scheduler_state`.
A client that is not selected does not step, so under partial participation it lags the global round count.
With `span` "round", the schedule restarts at every client update.
It steps after each optimizer step across that update's epochs and batches.
No scheduler state is kept.
A strategy's extra optimizers, such as Ditto's and FML's personal optimizers, are not scheduled within the round.

Set `strategy.reset_optimizer_each_round` to `true` to start each federated client update with fresh state for the main optimizer.
This includes Adam's moments and step counters.
The worker still restores parameter groups and follows the configured scheduler span.
The option defaults to `false`; strategy-managed auxiliary optimizers follow their own rules.

## Initialization policies run once, on the server model

`Random` keeps PyTorch's layer initialization.
Other policies run once on the canonical global model, immediately after construction under `runtime.seed`.
For example, `Average` sets selected body-weight patterns to `1 / input_length`.
Clients receive those shared values, so Ray workers do not re-randomize them.
Policies draw from the global torch RNG after construction.
The manifest records the policy, seed and each parameter it set.

## Held-out clients are their own population

`Grouped` keeps the ratio split for every client and holds out a seeded share of clients (at least one, never all).
Held-out clients never train or get selected.
They are scored on test only, as `unseen_*` metrics.
Pooled `test_*` metrics cover seen clients only.
They are not comparable with runs without held-out clients.
Each held-out client is scaled on its own early (train) portion.
The store fits scalers per client.
A strict zero-shot protocol would reuse seen-client statistics.

## Quantile levels come from the output shape

Probabilistic forecasting starts with a quantile head (`[B, H, C, Q]`).
Its levels are evenly spaced at `(k + 1) / (Q + 1)`.
The task's `num_quantiles` is the sole setting.
Losses and metrics read `Q` from the prediction rather than repeating a level list.
CRPS is the quantile approximation: twice the mean pinball loss over levels.
It is not analytic or sample CRPS.
With `Q = 1`, CRPS equals MAE.
Scores are on the scaled values, like every other metric so far.
Quantiles may cross because there is no monotonicity constraint.
No point projection is saved, so this task does not offer point metrics (MAE).
Calibration uses the outer central interval: the first and last levels.
Its nominal coverage is `(Q - 1) / (Q + 1)`.
`CoverageError` is the gap between empirical and nominal coverage.
`IntervalWidth` reports mean width on test only.

## XGBoost is one multi-output booster, never averaged

The XGBoost model maps a flattened input window to the flattened forecast.
The input size is `input_length * input_channels`.
It uses one histogram gradient-boosted tree ensemble.
Each fit continues from the saved trees, so every round adds `num_trees` trees per output value.
Its state is compact JSON tree data in a uint8 buffer.
The runtime carries it like any tensor.
Parameter averaging would corrupt it.
The model declares `STRATEGIES = ("LocalOnly", "Centralized")`.
The schema rejects other strategies.
Federated tree methods (histogram sharing, SecureBoost) are later strategy work.
The training loss is squared error, not the configured torch loss.

## Submodels slice widths from shapes and layer names

HeteroFL's source is Diao, Ding and Tarokh, ICLR 2021, [arXiv:2010.01264v3](https://arxiv.org/abs/2010.01264v3).
The official code is diaoenmao/HeteroFL at commit cc40f3e.
HeteroFL is the first leaf of `Sliced`, the physical-submodel branch of `PartialTraining`.
A client at rate r builds the model with `EmbeddingDimensions` (d_model and d_ff) at ceil(r * width).
The server compares global and submodel shapes and slices every axis that differs.
No model declares a layout: the unified layer names say it (see conventions.md, Layer names).
A model whose widths `Sliced` cuts inherits the empty mixin `models.base.Sliceable`.
HeteroFL, FederatedDropout, FedRolex, FjORD and eFD set `MODELS = ("Sliceable",)` and accept every such model.
A new model joins all five by inheriting it.
Before, each listed the same 13 or 16 names by hand, and FedRolex's copy (`HeteroFL.MODELS`) was not a literal, so the registry did not check it.
The recurrent models (GRU, LSTM, RNN) inherit it through `Recurrent`, whose `width_layout` keeps one set of hidden positions across the gates.
So HeteroFL, FederatedDropout and FedRolex now cut them too.
Depth options stay on the models (`exits`, `exit_head`, `depth`, `inference` on CNN; `step_sizes`, `kept_layers` on Transformer).
They add parameters that the global model holds and evaluates with, so a strategy cannot add them from outside.
Attention `query`, `key` and `value` outputs and the `output` input are [heads, head width].
A linear layer reading k * d_model flattened inputs reads [k, d_model]; PatchTST's and PiXTime's heads read [d_model, k] and set `width_major`.
The paper does not say how attention is shrunk; the official code keeps the heads and the first positions of each head, and so does KairoTS.
The Scaler is a forward hook on every layer whose output width shrank, so the output layer is never scaled; it divides by r in training only.
The optimizer starts fresh every round (the paper's rounds are independent), so a client whose width changes never loads mismatched optimizer state.
Static batch normalization's statistics query and Masked CrossEntropy are not implemented yet.

## Partial training starts with masked updates on whole groups

FedPMT's source is Wu et al.'s paper, arXiv:2311.10002v1.
[arXiv:2311.10002v1](https://arxiv.org/abs/2311.10002v1) Its title begins, "Straggler-resilient Federated Learning: Tackling Computation Heterogeneity."
It continues, "with Layer-wise Partial Model Training in Mobile Edge Network."
See Section III and Algorithm 1.

It retains a full forward pass and restricts backward updates to a suffix of layers.
KairoTS freezes whole parameter groups (one module's own parameters) with `requires_grad`, so the optimizer skips them.
Clients upload trained parameters; the server takes the unweighted mean over clients that trained each parameter.
Client-index depth assignment is the framework's allocation policy.
The citation does not establish full paper experimental equivalence.

## Codecs carry decoded values and bill the encoded size

`Message.encoded_bytes` records a computed upload size.
The tensors hold what the server would reconstruct.
Billing uses the codec's wire size, so bit packing is not simulated.
FedPAQ's stochastic rounding uses a domain-separated generator derived from the job seed.
It is separate from the worker's mini-batch generator.
Serial and Ray runs agree without coupling quantization draws to batch sampling.
The method source is Reisizadeh et al.'s FedPAQ paper (AISTATS 2020).
Its title is "FedPAQ: A Communication-Efficient Federated Learning Method with Periodic Averaging and Quantization".
The paper is arXiv:1909.13014v4.
[arXiv:1909.13014v4](https://arxiv.org/abs/1909.13014v4) Codec checks alone do not establish the paper's complete training and communication protocol.


## The run report groups by config hash

`python -m kairots report` reads every `runs/*/` directory.
It prints one row per task, source, model, strategy and config.
Each row reports `mean +/- std` over runs.
The config column is the first 8 characters of a sha256.
The hash covers resolved settings without the `runtime` namespace.
Runs that differ only in seed, device or executor share a row.
Any other setting change starts a new row.
Cells use ASCII `+/-` because the Windows console garbles `±`.
One module (`analysis/report.py`) replaces the planned io/aggregate/report split; split it when plots arrive.

## M4: one client per series, validation held out, MSE loss

M4 Hourly has 414 univariate series of different lengths.
Each series is one client (`Collection` kind, `PerFile`).
A client tensor stays one series, and windows never cross series.
`TestFold` forecasts the official 48-step test fold from prior history.
This matches TSLib's `last_insample_window` behavior.
Validation uses the last 48 training steps.
TSLib instead validates on the test set.
Train windows step by `train_stride` (24 in the config).
TSLib uses random cut points within the last `history_size * pred_len` steps.
The loss is the default MSE, not TSLib's SMAPE loss.
Values are not scaled (`Identity`), as in TSLib, because SMAPE is scored on the values the model sees.
MASE takes each window's whole history through Frozen's `history` argument.
For the test window, it uses the full training series, as `m4_summary.mase` does.
A per-channel affine scaler does not change it.
Check: the Naive model reproduces the M4 paper's Naive1 Hourly SMAPE 43.003 and MASE 11.608.

## TimesNet without time marks or imputation masks

KairoTS models take only `batch_x`.
TimesNet's embedding is value plus position.
TSLib's time-feature embedding is omitted because its weights would be averaged and never trained.
Reconstruction tasks (imputation, anomaly detection) use the forecasting head with `input_length == output_length`.
This matches TSLib's `anomaly_detection` path.
For imputation, TSLib normalizes each window with the mean and spread of observed positions only.
Here, the model gets no mask, so zeroed hidden positions count.
Classification uses a padding mask of ones (equal-length samples).
Task-path shape checks against TSLib establish neither numerical parity nor masked imputation fidelity.
They also do not establish paper benchmark fidelity.

Series Stationarization uses each window's per-channel population variance.
It adds `1e-5` before taking the square root.
De-normalization scales the prediction and then adds the input mean.
This follows Algorithm 2 of Non-stationary Transformers and corrected arXiv v4 Equation 2.
The original 2022 Equation 2 incorrectly puts the mean inside the product.
TimesNet paper Equation 1 specifies `ceil(T / frequency)` for each period; the pinned official implementation floors it.
KairoTS follows the explicit paper equation.
For lengths where the quotient is not integral, the padded 2D reshape can differ from that author-code version.
The fixed-weight TSLib comparison uses a length divisible by its selected frequencies.
A separate length-10/frequency-3 fixture checks the paper's ceiling behavior.
Calendar embedding, imputation masks and other paper details remain implementation gaps.

## A PeMS district is one network frame; PerNode makes the clients

KairoTS keeps the network as one long `date, node` frame (`SpatioTemporal` kind).
The manifest stores the road graph (`PEMS08.csv`, 295 edges; PEMS03 547, PEMS04 340, PEMS07 866).
The partition decides the clients.
`PerNode` creates one client per sensor.
A later graph model can read the whole network.
The config keeps sensors 0 to 7 so smoke runs stay short; `nodes: []` selects all 170.
No model reads the graph yet.

## TENT adapts LayerNorm, keeps eval mode, scores pre-update

TENT (Wang et al., ICLR 2021) adapts BatchNorm affine parameters with test-batch statistics in train mode.
KairoTS models have no BatchNorm.
`TENT` adapts LayerNorm and GroupNorm affine parameters.
It keeps the model in eval mode, with dropout off.
This is a partial implementation: BatchNorm support and the paper's offline adapt-then-score protocol are missing.
Each batch returns the prediction from the forward pass of its last update step.
With one update per batch, the current LayerNorm/GroupNorm path's first batch matches frozen evaluation.
Canonical BatchNorm TENT recomputes target statistics before predicting.
Its first batch therefore need not match frozen evaluation.
`Adapted` adapts every test evaluation (each round).
It starts each client from its own parameters and restores them afterwards.

## Jena weather drops one repeated date and keeps TSLib's error codes

TSLib reads `weather.csv` by row position.
KairoTS windows by date.
The file repeats 2020-05-12 06:00, which made the inferred step zero and every window invalid.
The source keeps the first of the two rows.
The 1 h 40 min gap on 2020-05-29 stays a gap, so windows across it are skipped (TSLib joins them).
The -9999 wind error codes are kept, as in TSLib, so results stay comparable.

## Combining datasets is a setting, not a dataset

`RowConcat`, `ColumnConcat`, `NodeConcat` and `FeatureJoin` hold no data of their own.
They were sources that wrapped a `member` source until v0.7.1.
They are now the `combine` setting of `data.source`, so `data.source.name` is always the dataset that is read.
A config written as `"source": {"name": "RowConcat", "member": "Electricity"}` becomes `"source": {"name": "Electricity", "combine": "RowConcat"}`.
Everything after loading reads `data.input_channels`, the names after combining.
A strategy's `SOURCES` is checked against the combination when one is set, because combining changes the structure of the clients.
`RowConcat` turns each channel into a univariate series and client.
For an Electricity-style set, this means one household per client, each with its own cuts and train-fitted scaler.
`Centralized` trains one univariate model on all of them stacked by rows.
`ColumnConcat` turns each client into channels of one multivariate client.
It inner-joins on date with no fill.
Because model width comes from the config, `ColumnConcat` needs its channel names listed in `input_channels`.

## FeatureJoin joins on exact timestamps only

`FeatureJoin` joins `data.source` with the datasets in `join_with`.
Its only key is `date`.
Each dataset must have one client.
Its `input_channels` become `<dataset>/<channel>`.
Datasets are inner-joined on exact date matches.
Unmatched dates are dropped, and a duplicate date raises an error.
No nearest-time or as-of matching is done.
A row never reads an observation from a later timestamp.
Release delays (a feature published after its timestamp) are not modelled.

## Prequential runs on the test phase, batch-causal

TSLib has no online protocol.
`Prequential` walks each client's test windows in time order after the frozen pass.
The evaluator predicts a batch at once.
Updates before it use only windows whose targets end by the batch's earliest origin.
Windows inside a batch never learn from each other.
With batch size B and stride 1, a window's targets wait for the next batch whose origin passes them.
Each client restarts from its own parameters with a fresh learner optimizer.
The model is restored after the test phase.
Federated training never sees test targets.
Online updates use the experiment learner's optimizer and learning rate, `steps` per release.

## Online optionally replays the test stream and measures retention on validation

TSLib has no continual protocol.
`Online` runs inside `Prequential`, so its stream is the test stream.
The replay buffer holds only released test windows, never train or validation windows.
It restarts with each client.
Retention scores the client's end-of-stream model on its validation windows.
Those windows come from the period just before the stream.
The score is compared with the frozen model.
There are no task boundaries or per-task forgetting matrix.
Replay sampling uses the buffer's own seed, not the experiment seed.

The Online and OnlineReplay configs cut each client 20 / 5 / 75.
These are warm-up train, validation and stream shares.
This follows FSNet's online-forecasting split (Pham et al., 2023; `Dataset_Custom`).
Most of the series is streamed.
`--data.split.ratios` changes the split.
FSNet's ETTh loader keeps only the first 20 months (4 / 1 / 15 months); KairoTS cuts the whole file by ratio.

## Leakage audit: what training may and may not see

`scripts/leakage.py` trains twice, once with the test set poisoned.
It requires bitwise-identical train/validation numbers and parameters.
Scalers fit on train rows (series: up to the last train target; panels: train samples).
Train and validation windows end before the next cut, and the best checkpoint is picked on validation.
Test scores are logged every round but never select anything.
`Adapted` and `Prequential` touch test data only inside the test phase and restore the model.
One known exception outside training is `Calibrated` with `calibration="train_test"`.
This is TSLib's anomaly protocol, not the default.
It sets the threshold from unlabeled test scores.

`CompleteWindowRatio` places per-client cuts at a share of the rows.
The borders do not move with input or output length.
Missing values cannot move them.
For hourly ETTh at 0.8, the train/test border is row 13936.
Train uses rows 0 to 13935.
Test starts at row 13936 and runs to the last row.
This gives 3293 test windows for 96-to-96.

## Forecasting configuration and scoring

The forecasting examples use `FedAvg` and `Frozen`.
They use Adam at 1e-4, batch 32 and one shuffled local epoch.
Client optimizer and scheduler state persist.
Model aggregation is weighted by train windows.
The aggregated model is evaluated after each round.
These are example settings, not a paper benchmark recipe.

Reports select the final round, or the best validation round when validation is configured.
Every scored value has equal weight in pooled MSE.
`generalization_test_mean_client_mse` instead averages per-client MSEs.
`Standard` uses the population standard deviation and keeps scale 1 for constant channels.
Partial participation selects `ceil(n * join_ratio)` clients.
`CompleteWindowRatio` permits test lookbacks into earlier splits by default.
The forecasting examples set `lookback_crosses_boundary` false.

## Generalization and personalization scores

Generalization (`generalization_*`) loads the server model into every client after aggregation.
A strategy whose clients keep their own parameters is also scored with those parameters.
Examples include Ditto's and APFL's personal models, local layers and a `client_model`.
These results use personalization (`personalization_*`).
Traditional methods report generalization only, since a client's model is the server model.
Keys follow `<population><scoring>_<cohort><phase>_<pooled|mean_client>_<metric>`.
One example is `unseen_generalization_test_pooled_mse`.

## Client groups and cohorts

`groups` lists client groups.
Each group can override the experiment's `data` components, `model` fields and `client_model`.
Each group also keeps `clients`, the partition client IDs; an empty list means all clients.
A group component with the base component's name, or no name, overrides its fields.
A different name replaces it with its own defaults.
Each group prepares its own clients, cuts and train-fitted scalers.
Run client IDs number the kept clients in group order.
The manifest keeps each client's `partition_client_id`.
The server model (`model`) is resolved on each group's data.
It must have the same parameter shapes in every group.
A model with per-channel weights therefore fails across groups with different channel counts.
A strategy with `SERVER_SCORED = False` (PiXTime) has no complete server model.
Only the parameters it sends must agree, and clients are scored with their own models only.
`client_model` is the model a client trains and is scored with when a `CLIENT_MODEL` strategy shares another model.

Clients whose scoring models have the same parameter names and shapes form a cohort.
Each cohort has one architecture, width and depth.
The manifest lists cohorts under `cohorts`.
Scores cover every client, and each cohort alone (`personalization_cohort0_test_*`) when there are several.
Pooled scores across groups mix units when `evaluation.inverse` is on; the scaled default keeps them comparable.
Groups and `client_model` are scored by the `Frozen` protocol only.

## test scores are scaled by default

Test metrics are scored on scaled values by default.
With `evaluation.inverse` true (TSLib `--inverse`), each client's train-fitted scaler is undone.
This applies to predictions, targets and MASE history before test metrics.
Raw errors show how a model handles a channel with a large range.
Scaled errors hide this behavior.
Validation stays scaled, so the best-checkpoint choice is the same either way.
Classification labels are left alone.
`BottomUp` turns inverse on by default, since reconciliation sums raw values.
ETDatasetHour DLinear gives scaled test MSE 0.2682070732116699 after 2 rounds.
With `--evaluation.inverse true`, test MSE is 10.65915584564209.

## Validation is opt-in outside anomaly detection

TSLib splits ETT 12/4/4 months and other sets 70/10/20.
It reports the test score of the epoch with the best validation loss.
KairoTS defaults to train/test 80/20 with no validation.
It reports the final round, so no data is held out only to pick a round.
A validation share turns the best-round pick back on.
Set `ratios` to [0.7, 0.1, 0.2], `validation_windows` or `validation_ratio`.
Anomaly detection keeps a validation split, because its threshold is calibrated on validation scores.
`Prequential` reports forgetting only when validation windows exist.

## Covariates: role layout, NaN horizon, TiDE

TSLib passes time marks (`x_mark`, `y_mark`) next to the values and leaves each model to read or ignore them.
KairoTS declares roles on the task.
`target_channels` identifies the targets; other source channels are past-observed covariates.
`calendar` identifies TSLib's `timeF` features from `data/calendar.py`.
The store appends the calendar features, unscaled, after the scaled channels.
`Forecasting.prepare` gives the model `[targets | past | calendar]` over `input_length + output_length` steps.
It sets horizon values of targets and past covariates to NaN.
A value not observed at the forecast origin cannot reach the model.
A run requesting covariates is rejected if the model does not declare `COVARIATES`.
Covariates are never silently ignored.
Inverse scoring and MASE history use the target columns only.
Release lags, forecast vintages and static covariates are not modelled.

`TiDE` follows TSLib `models/TiDE.py` with two differences.
Each stacked residual block has its own weights.
TSLib's `[ResBlock(...)] * n` repeats one instance, so its stack shares weights.
The flattened history of past-observed covariates is an extra encoder input.
TSLib's TiDE has no past-only covariates.
Without calendar features the feature encoder is left out instead of reading zeros.
Defaults follow TSLib's ETTh1 script (hidden 256, decoder output 8 per step, dropout 0.3).
On ETDatasetHour OT, scaled test MSE was 0.0920 with HUFL and calendar covariates after 3 rounds.
With OT alone, it was 0.0919.
DLinear on OT alone gave 0.0849.

## Self-supervised pretraining is two runs and an initialization policy

The design sketch has `paradigms/SelfSupervised.py` and `training/stages/`.
The pretext task is the existing `Imputation` task.
It uses random masked reconstruction, as in TSLib.
Fine-tuning is a second run with `initialization` set to `Pretrained`.
It copies each checkpoint tensor whose name and shape match.
It leaves the rest at native values.
For TimesNet, this means the `predict` projection mapping `input_length` to `input_length + output_length`.
`configs/examples/imputation/ETDatasetHour-TimesNet-Pretrain.json` writes to `runs/pretrain`.
`configs/examples/forecasting/ETDatasetHour-TimesNet-FineTune.json` reads the latest run there.
Both use `cut: "shared_calendar"`.
The splits cut at the same timestamp even though their windows differ in length.
A per-client cut counts windows, so a shorter pretext window would move the cut later.
`Pretrained` refuses a pretraining run whose held-out data starts after this run's.
This fine-tune freezes no weights (`Transfer` can).
Smoke runs the pretraining config first and fine-tunes from its temporary checkpoint.

## Vertical FL is the SplitNN strategy and model, not a federation package

The design sketch has `federation/Vertical.py`.
Vertical training pairs the `SplitNN` strategy with the `SplitNN` model.
Each names the other, so FedAvg on SplitNN or SplitNN on another model fails at config time.
Parties own channels of one timeline.
The label party owns the targets.
Each feature party owns a block of past-observed covariates (`party_channels`), in source order without the targets.
Rows are aligned by date because they come from one table, or from `FeatureJoin` for parties in different files.
Synchronous split learning on one aligned client equals end-to-end training of the block-structured model.
The strategy trains it like `Centralized`.
Per training window and epoch, it bills each feature party's cut-layer activation up and its gradient down.
Evaluation activations are not billed.
Vepakomma et al. run the label party's top model on the server.
They add no label-party residual.
Here, the label party also maps its target history linearly to the horizon, as DLinear-style models do.
All parties run in one process, so no privacy property is claimed.

## Transfer is a strategy, a split budget and the Pretrained guard

The design sketch has `federation/Transfer.py`.
The transfer setting has three pieces.
The source run can be `ETTh1-TimesNet-Source.json`, using FedAvg on the source population and writing to `runs/source`.
The target run uses the `train_windows` split and a few-shot budget in windows per client.
That budget uses the last train windows before the cut.
The `Transfer` strategy lets each target client fine-tune the `Pretrained` model alone.
It holds fixed the `frozen` parameter patterns.
FedHealth (Chen et al., 2020) freezes convolution layers and retrains fully connected layers.
`ETTh2-TimesNet-Transfer.json` mirrors this by freezing the TimesNet embedding and blocks.
Its CORAL alignment between source and target features is not implemented.
The scaler still fits on every target train row up to the cut, not only the budgeted windows.
`Pretrained` holds a source client to the target's earliest held-out timestamp.
ETTh1 and ETTh2 share a calendar.
A later source window could carry information about the target's test period.
Source and target share channels, so no channel correspondence is mapped.


## TourismLarge carries the summing matrix; BottomUp reconciles

`TourismLarge` reads Nixtla's copy of the Australian domestic tourism hierarchy.
It uses `data.csv` and its summing matrix `agg_mat.csv`.
It refuses data whose series do not equal the sums of their bottom members.
The manifest keeps the summing matrix as each channel's bottom-level members.
A model forecasts all 555 channels independently; under `Frozen` the forecasts need not add up.
The `BottomUp` protocol keeps the bottom-level forecasts.
It sums them in raw units through the matrix and scores every level.
The forecasts therefore add up.
Bottom-up still trains on every series; MinT and other optimal-combination methods are not implemented.
The split is the usual ratio split on 228 months, not Nixtla's last-12-months test.

## Irregular is a Panel with padded observation rows

The design sketch has `Source -> Irregular`.
`Irregular` subclasses `Panel`.
The store, splits and panel views handle it unchanged.
Each row is one observation time of a sample.
`time` is the first channel.
Unobserved values are NaN.
Trailing padding rows are NaN everywhere.
The `Standard` scaler skips NaN, so it fits on observed train values only.
`PhysioNet2012` uses set A for training and set B for testing.
It creates one client per ICU type.
It keeps every variable, including Age, Gender and Height, as channels observed at time 0.
`KFold` reproduces GRU-D's protocol on set A.
It uses contiguous, unshuffled chunks.
The test chunk is `test_fold`; validation is the next chunk.
Each ICU type is one client, and set B is unused.
The config reports AUROC per fold.
The official code uses top dropout of 0.3 plus input and recurrent dropout inside the cell.
`GRUD` omits those dropout settings.
ICU type is the client, not a channel.
Raw values are not cleaned (a few temperatures are negative).
`GRUD` reads the mask and time channel and declares `MASKS`.
The schema refuses models without `MASKS` on an `Irregular` source.

## Control is a task, an environment, a learner and a loss

The design sketch has `paradigms/Reinforcement.py` and `training/methods/`.
The Battery decision problem is `environments/Battery.py`.
The `Control` task keeps horizon prices, the last channel, as the target.
The policy therefore never reads the prices.
`Reinforce` is a learner that owns its objective: sampled actions and return-to-go minus the batch mean.
Evaluation uses the frozen protocol.
Greedy actions are scored by the `Return` loss and metric.
The policy acts closed loop on a charge grid.
It emits one row of logits per charge bin for every step, using only history.
The environment reads the row for the current charge.
`charge_bins=1` is the open-loop plan.
The configs keep the load raw with the `Identity` scaler.
The policy standardizes each window.
Price is the load floored at zero, so returns are in load units times energy.
`ForesightReturn` is the best return when prices are known.
It uses dynamic programming over charges reachable from the initial one (41 with the default battery).
The `Return` losses and metrics and the learner use `Battery` directly; a second environment needs a selection field.
`ETDatasetHour-Battery` federates the policy over ETTh1 and ETTh2.
FedAvg uses a sample-weighted average.
Serial and Ray give the same result.

## Generation is unconditional synthesis scored on samples

The generation tasks follow the financial time-series generation survey taxonomy (Zhang et al., 2026).
Extrapolation is `ProbabilisticForecasting`, and imputation is `Imputation`.
Synthesis is `Generation`, a DDPM (Ho et al., 2020).
Its `Denoiser` predicts the noise of a whole window.
The `Generative` protocol follows TimeDP's evaluation (TimeCraft, `metrics/metrics_sets.py`), with these differences:

- TimeDP scores univariate windows under one global z-score.
  KairoTS scores multivariate windows on each client's train-fitted scaler.
  MMD flattens the whole window.
- TimeDP's flat KL uses 50 bins on the real edges and a `1e-9` floor.
  KairoTS replaces it with per-channel 1-Wasserstein distance.
  This stays finite when samples leave the real range.
- The survey's temporal checks are `ACFError` (lags 1 to 10).
  Its cross-sectional check is `CorrelationError`.
  `DCR` checks memorization as a ratio to held-out real-window distance.
- Real windows use TimeDP's stride (`output_length`).
  Each client scores about `test rows / output_length` windows.
  `DCR` searches every train window.
- The sample metrics score the test phase only; validation reports the denoising loss, which picks the best round.
- TimeDP clamps each clean-window estimate to [-1, 1].
  It uses centered-PIT scaling, 200 steps and betas 5e-4 to 0.1 on a square-root grid.
  KairoTS clamps the z-scored estimate to `clip = 5`.
  It keeps DDPM's 1000 linear steps (1e-4 to 0.02).
  Without the clamp, the reverse process divides by `sqrt(abar_T)` overall, about 158.
  An undertrained denoiser's samples blow up: sample std 11 against 1 on ETDatasetHour.

- TimeGAN's discriminative and predictive scores train a GRU classifier and a GRU next-step predictor.
  `DiscriminativeScore` is a leave-one-out 1-nearest-neighbour two-sample test (`|accuracy - 0.5|`).
  `TSTR` fits a one-step linear autoregression with 4 lags.
  It uses least squares on the samples and train windows.
  It reports the ratio of their held-out MSEs.
  Both are closed form, so scoring trains no second model.

- The survey's stylized return checks include `KurtosisError` (excess kurtosis).
  They include `VolatilityClusteringError` (ACF of `|x|`) and `LeverageError` (`corr(x[t], x[t + tau]^2)`, lags 1 to 5).
  They also include `VaRError` and `ESError` (the 5% lower tail).
  Each is the mean absolute real-minus-generated difference per channel.
  They are not in `Generation.METRICS`; a config lists them.
  They read the scaled windows, so the scaler's shift and scale enter VaR and ES.
  The tail index (Hill estimator) is not computed: it needs a choice of the number of order statistics.
  At the 5% level, a Gaussian with the real variance has VaR and ES close to those of a heavy-tailed series.
  These checks mostly catch a wrong scale or skew.

`GoogleStock` is TimeGAN's `stock_data.csv` (the TSGBench Stock set).
TimeGAN's loader reverses rows before windowing.
KairoTS keeps the file's chronological order, so the time split puts the latest days in test.
With `returns`, every channel is its daily log return.
These returns are heavy tailed, with excess kurtosis 9 to 21 per channel.
The largest move is about 16 standard deviations, so the stock config sets `clip = 20`.

Not computed: conditional generation.
Only `Denoiser` reads the diffusion step channel, so another model fails on its input width.

## Resume is per round

With `save_checkpoints`, every finished round writes `checkpoints/resume.pt`.
It stores global and kept client parameters.
It stores every client state: optimizer, scheduler and model.
It also stores accepted operations, rows so far, byte count, best validation round and torch random state.
`runtime.resume` names the run directory.
The run reloads that state, drops rows from the interrupted round and continues.
Its rounds then equal an uninterrupted run's.
A completed run deletes `resume.pt`.
Job seeds are derived from the run seed, the round and the client, so no worker random state needs saving.
Prequential regimes (Online) run inside one evaluation pass.
They restart their replay buffer and stream there, so a round boundary holds no stream state.
A round interrupted mid-way is redone from its start.
A resume is refused before anything is written if the resolved config differs from the run's.
The comparison excludes `runtime.resume`.
Resume is also refused if prepared data differ.
This includes manifest raw-file hashes, splits and scalers.

## Training batches are gathered on every pass

A client update does not hold its training windows.
Each pass (epoch) gathers them again by replaying the job's generator from one saved state.
Every pass therefore sees the same shuffle, augmentation noise and imputation masks.
Augmentation noise and masks are drawn batch by batch, so with both on their draws interleave.
Pooled training (`Centralized`) shuffles whole batches across clients and holds one pass's batches.


## Class-incremental training and FLwF-2

`training.name = "ClassIncremental"` divides classification labels into consecutive, disjoint class groups.
`strategy.iterations` rounds run per group; each round receives a disjoint share of that group's training examples.
Scalers fit only on the first group's training samples, so a later class cannot affect earlier training.
Optimizer, teacher and reservoir state belong to the client checkpoint.
`continual.json` stores a lower-triangular end-of-task accuracy matrix `R`.
It also stores the final average and forgetting.
Forgetting is best previous accuracy minus final accuracy on old tasks.
`paper_round_average_R` also averages accuracy over each task's communication rounds.
This follows Usmanova et al. (SmartComp 2022), section 4.1.

`FLwF2` implements that paper's classification Algorithm 1.
Every student starts from the server parameters.
The frozen teachers are the current server model and the previous-round client model.
The first round has only the server teacher.
The objective is `alpha * class_loss + beta * client_loss + (1 - alpha - beta) * server_loss`.
Each term sums cross entropy over samples and classes.
Distillation uses temperature-scaled probabilities, with no extra `temperature**2` multiplier.
Defaults are temperature 2, alpha 0.001, beta 0.7.
Teacher parameters stay client-local and are not network messages.
`personalization` scores local models on seen classes.
`client_generalization` scores them on all classes.
`generalization` scores the server model on all classes.
The BasicMotions configs exercise the algorithm; they do not reproduce the paper's six-class UCI HAR/CNN benchmark.

## Cross-dataset zero-shot forecasting

`ZeroShot` scores a pretrained, channel-independent DLinear once, with no client updates or communication.
Every checkpoint parameter and buffer must load.
Source and target model configs must match except for `input_channels`.
Results use `cross_generalization_test_*` keys.
ExchangeRate has eight currencies and 7,588 daily rows from 1990-01-01 through 2010-10-10 in the TSLib CSV.

Run `configs/examples/forecasting/ExchangeRate-ZeroShot.json` directly.
Its `strategy.source_config` names `configs/examples/forecasting/ETDatasetHour-DLinear-Source.json`.
The source config must describe an independent, ungrouped training run.
Its model settings must match except for channel count.
Source training saves checkpoints.
A completed run is reused only if its resolved config, current prepared-data keys and complete checkpoint match.
Failed, partial, incompatible and damaged runs are skipped.
Otherwise the source trains first.
Source config paths resolve from the working directory, like other config paths.

An explicit saved run selected with `--initialization.run_dir` takes precedence.
The target's resolved config and manifest record the concrete source run.
A target resume keeps that source even if its config changes or disappears.
Source runs use their own configured run directory; target run options do not change source training.
Target scoring still has no training jobs or communication.

The target scaler fits on ExchangeRate's training rows.
It is target-domain preprocessing, not target model fitting.
`Pretrained` enforces its calendar cut for same-named clients and for other clients of the same dataset family.
Different known families skip only the cross-population comparison; the manifest records that reason and the source run.
Unknown, composite and grouped families keep the conservative calendar check.

## Gaussian likelihood and tail magnitude scoring

`LikelihoodForecasting` selects DLinear's `Gaussian` head.
The head returns a mean and positive standard deviation per position.
`GaussianNLL` includes the Gaussian normalizing constant and ignores non-finite targets.
The mergeable `GaussianNLL` metric uses the same density.
Inverse scoring transforms means and standard deviations separately.
The standard deviation is never shifted by the scaler mean.

`HillError` compares the per-channel Hill extreme-value index of real and generated magnitudes.
The estimator is the mean log excess of the largest `k` values over the next order statistic.
It estimates xi = 1/alpha, not alpha.
Its standalone `hill` function requires an explicit `tail_count`; the metric uses
50. At least 51 positive tail observations are needed for that metric setting.
    The formula is Hill (1975), as stated in Kim and Lee (Bernoulli 2009), Eq. (2.4).
    This finite-sample comparison does not test Pareto-tail assumptions or select an optimal threshold.


## Conditional diffusion source choices

CSDI follows Tashiro et al. (NeurIPS 2021, arXiv:2107.03502v2).
It uses their conditional architecture and concatenated temporal embeddings.
Its printed forward noise coefficient and reverse prefactor conflict with its cited DDPM equations.
The implementation uses DDPM's square-root noise coefficient and reciprocal square-root one-step alpha.
It also uses the posterior variance.
These choices match official CSDI commit `7f24a436f08d98853a6b43d4f7f04e5a65ecdf27`.
Defaults are four 64-channel blocks, eight attention heads, 50 quadratic diffusion steps and 100 samples.
The pinned official implementation supplies omitted Transformer internals: feed-forward width 64, GELU and dropout 0.1.
Random, historical, mixed and known-test-pattern training choices are supported.
Known patterns are conditional masks (true means available).
ElapsedHours can supply explicit timestamps; otherwise positions use a unit grid.

TimeGrad follows Rasul et al. (ICML 2021, arXiv:2101.12072v2) wherever the paper is explicit.
It uses arithmetic context means and prediction-interval noise loss.
It uses ReLU from the architecture figure.
It uses circular padding that preserves the channel dimension.
It uses 32-dimensional Transformer positional embeddings.
The author implementation is `zalandoresearch/pytorch-ts` at `7860c9693d55b5c086867477cc33c89485ed0167`.
It supplies unspecified projection sizes, categorical embedding width, LSTM dropout and frequency lags.
Daily lags are 1, 7 and 14; hourly lags are 1, 24 and 168.
The daily example uses weekday cosine/sine features.
The author implementation's absolute-mean scaling is not adopted.
Neither are its context-plus-prediction loss or growing-frequency diffusion embeddings.
LeakyReLU in explicitly labeled ReLU blocks is also not adopted.

Diffusion examples select windows at stride 512 while retaining full network, diffusion and sample settings.
This is a small runnable scenario, not a reproduction of benchmark splits or reported performance.
Centralized training keeps optimizer state across one-epoch updates; the existing validation selector chooses an epoch.
CSDI decays Adam's rate at 75% and 90% of the configured 200 updates.
TimeGrad's 100-update cap supplies candidates for validation selection.
It does not claim that the paper specifies a universal epoch count.
Empirical marginal and channel-sum CRPS are reported in data units.
Normalized CSDI CRPS divides by total target magnitude.


The diffusion noise objectives retain the papers' squared vector norms.
They sum over predicted coordinates, then average over sampled windows and time steps.
CSDI does not normalize each batch by its number of held-out coordinates as the author code does.
TimeGrad aligns calendar covariates to the previous time step in its recurrent state.
This follows its recurrent-state equation.
Author code aligns them to the predicted step.
Both choices concern method equations and remain explicit.


## Classwise Dirichlet partitions

`Dirichlet` implements Yurochkin et al.'s classwise partition (ICML2019, arXiv:1905.12022v1).
It does not implement Hsu et al.'s clientwise class-mixture draw.
For each label, sampled client proportions are multiplied by an indicator.
The indicator checks whether a client has fewer than N / num_clients samples.
The proportions are then renormalized.
This follows `IBM/probabilistic-federated-neural-matching` at `f44cf4281944fae46cdce1b8bc7cde3e7c44bd70`.
The source is `experiment.py:partition_data`.
The balancing step changes partition ownership relative to an unbalanced draw.

The original code uses a minimum of10 samples per client and an unbounded rejection loop.
KairoTS keeps its configurable minimum (default2).
It rejects impossible total sizes immediately.
It limits rejection to100 full draws.
An invalid or numerically underflowed normalization raises a diagnostic instead of creating an incomplete partition.
Randomness is isolated in `default_rng(seed)`; legacy global-RNG seeds do not identify the same draws.
A direct comparison injects the same Generator into both functions.
It checks identical ownership at the author's minimum10.


## Validation direction for shared loss and metric names

A metric with the same name as the loss supplies that result key's reported quantity.
`Return` therefore reports positive reward, while its loss is negative reward when the metric is omitted.
Checkpoint selection uses the metric's `DIRECTION` when that metric is selected for validation.
Otherwise, it minimizes the loss.
Resume checkpoints record the selection direction.
A control checkpoint created with the incompatible minimization rule must be rerun.
Its saved best checkpoint may already be wrong.
It cannot resume under maximization.


## Time-segment continual forecasting (protocol of Hallak and Kem)

`training.name = "TimeSegments"` follows the scenario of arXiv 2510.21491 under this library's rules.
Each Beijing station is a client.
The example configs use 12 date ranges from the pinned author notebook.
[pinned author notebook](https://github.com/khaledhallakk/cf-federated-timeseries/tree/f20147be55cd189a54dc8bcfea18071fc5861562) They are half-open row ranges in the hourly release starting March 1, 2013.
The base spans May 1, 2013 through May 3, 2014; the 11 seasonal tasks span May 5, 2014 through February 2, 2017.
Every task is cut 80/20 by time (`TaskWindowRatio`).
Windows never cross a task boundary.
The scaler fits on task 0's training rows only, excluding the unused prefix.
May 4, 2014 is unused.
The author notebook treats it as a separate base test day.
These configs retain a test share within the base task.
Explicit `task_ranges` preserve the unequal seasonal lengths; uniform 91-day approximations do not match those dates.
Numbers are not compared with the paper.
Its released code cannot build the task loaders.
It scales with all rows, including test periods, and selects hyperparameters on test sets.
Deliberate differences:

- `P` is 12 by 12.
  The base task is task 0, not a separate initialization.
  AF, AP and AvgPerf use the paper's formulas on this matrix.
- Every task, including the base, runs the same number of rounds.
  The example configs use 20 rounds, compared with the paper's 500 and 30.
  Each round uses one local epoch and FedAvg.
- RMSE is the square root of the pooled test MSE of the standardized target.
- DLinear on the target channel only replaces the paper's LSTM on all features.
  The target is TEMP, 12 hours to 6.
  DLinear does not read covariates.
  `wd` (categorical) is dropped.
  TEMP has the fewest missing values and a strong seasonal cycle.
- Missing values: the scaler is `Standard` with `imputation = "masked"`, as declared by the source.
  Windows containing a missing value are not formed.
- Replay uses the library's reservoir buffer of earlier tasks' windows.
  `replay_size` windows are drawn per round.
  The paper's k-means coreset selection is not ported.
  EWC, LwF and SI are not implemented.


## ETT benchmark borders, drop-last and patience

`CompleteWindowRatio.cut_rows` gives the validation start row, test start row and last used row.
It reproduces fixed ETT loader borders from DLinear and TSLib.
For hourly ETTh1, the borders are 12, 4 and 4 months of 30 days.
The rows are 8640, 11520 and 14400.
Validation and test windows may look back across their start row.
Rows after the last border are never used.
A 336-to-96 split therefore has 8209, 2785 and 2785 windows.
Ratio cuts cannot give these counts, because they keep the rows after row
14400. The scaler still fits only on rows 0 to 8640.

`view.drop_last` drops the short final batch of each shuffled training epoch, as the source loaders do.
Evaluation batches are never shortened.
Several source loaders also drop the last test batch (`drop_last=True` for test), which the FITS README (Important Update, 2023-12-25) reports as a bug.
It names PatchTST, DLinear (AAAI version), Informer, Autoformer (NeurIPS version) and FEDformer, and its fix scores every test window, as KairoTS does.
Papers built on those loaders report scores on the kept windows only, so compare against the FITS README's rerun numbers where they exist.
On small sets the gap is large.
PatchTST on ILI (H 24 to 60) scores 1.30, 1.66, 1.66 and 1.44 with the official code.
With the fix it scores 1.99, 2.01, 1.68 and 1.72.
KairoTS gives 2.18, 1.90, 1.59 and 1.72.
On Weather the dropped windows are a few out of about 10,000, and the paper and fixed numbers agree.
`evaluation.patience` stops after that many rounds without a better validation score.
Setting it to 0 never stops.
Reported test scores use the best round, equivalent to restoring the best checkpoint.
The source selects on the mean of per-batch validation losses.
KairoTS selects on pooled validation loss.
They differ only through the last short batch.

`configs/examples/forecasting/ETTh1-Informer.json` keeps the paper model (see Informer source choices) on these borders.
The paper has a three-layer distilled encoder with a one-layer replica.
It uses two decoder layers, full cross-attention and learned categorical timestamp tables.
TSLib's port has a two-layer encoder with one distilling layer and a one-layer decoder.
It uses ProbSparse cross-attention and a continuous `timeF` calendar projection.
No TSLib compatibility fields exist.
A score gap reflects these architecture differences and random streams.
It is not evidence for or against either implementation.

## TimesNet classification on EthanolConcentration

`configs/classification/EthanolConcentration-TimesNet-*.json` follow the TimesNet paper (Wu et al., ICLR 2023).
They use two layers, `k` 3 and `d_model` 32.
The paper omits `d_ff` (32), six Inception kernels and dropout (0.1).
These settings come from TSLib's `scripts/classification/TimesNet.sh` and `run.py`.
That script uses three layers for this dataset, which conflicts with the paper's two; these configs keep two.

TSLib's loader standardizes each fold with that fold's mean and spread.
The test fold is therefore scaled with test statistics.
KairoTS fits the scaler on train only.
Its Ethanol-only `instance_norm` is `InstanceNormalized`.
It removes the per-channel mean over steps.
Then each step is divided by the spread across channels, not over time.
Padding masks are all ones because the series have equal length.

The recipe uses Adam at 0.001, batch 16 and gradient-norm clip 4.
It runs 30 epochs with patience 10 and `Halving`.
TSLib uses `lradj="type1"` with rate `0.001 * 0.5 ** (n - 1)` after every fifth epoch.
TSLib saves a checkpoint on `accuracy >= best`.
A tie keeps the later epoch and resets patience.
A named `evaluation.selection_metric` does the same.
TSLib also seeds every run with 2021 and cannot select on validation.

`-TestSelected` is TSLib's protocol.
It reports the checkpoint that maximizes TEST accuracy (`evaluation.leaky_test_selection`).
This option defaults off and is refused when the split has a validation fold.
Its score is optimistically biased.
The `-ValidationSelected` config holds out 20% of train per class.
It selects on validation accuracy.
This is the clean result and uses a different protocol from the printed number.

The clean protocol uses a validation fold of 20% of train, stratified by class and drawn with split seed 0.
The scaler fits on train only; instance normalization is per series.
The reported checkpoint maximizes validation accuracy.
Test is read once for the reported score.
Test never selects, stops or scales anything.
It makes no claim about a published number.
The archive files are the official UEA release mirrored on Zenodo (record 11206212), pinned by sha256.

## TimesNet imputation head

`MaskedImputation` hides positions like `Imputation`.
It packs model input as `[values | observed mask | calendar]`, with hidden values zeroed.
TimesNet's `Imputation` head follows TSLib's `imputation`.
It takes the mean and spread over observed positions only; hidden zeros do not count.
Calendar marks pass through a bias-free linear time-mark embedding.
This is added to the value and position embeddings.
The embedding uses `calendar_channels` and four hourly `timeF` features.
The projection keeps the time axis.
The `Forecasting` head also takes `calendar_channels`.
The task packs `[values | calendar]` over history plus horizon.
The head embeds history rows' marks like TSLib's `x_mark_enc`.
Horizon marks are unused, as in TSLib.
Table 13 sets the four hourly `timeF` features used by TSLib's scripts for every dataset.
`freq` stays `h`, including for ETTm and ILI.
The classification head refuses `calendar_channels`.
`Imputation` with `TimesNet` (no mask, no marks) is not the paper's setup.
Target windows are disjoint (2785 for validation and test on ETTh1), while TSLib slides one step (2881).

## TAFAS adapts through the prequential path

TAFAS is from Kim et al. (AAAI 2025, arXiv:2501.04970; original code kimanki/TAFAS).
It trains two gated calibration modules around a frozen forecaster on test-stream forecast error.
One target is the first `p` steps of a mini-batch's first window.
These steps are observed once its last window has arrived.
The other target is the full target of the most recent earlier mini-batch whose horizon has passed.
Its loss needs targets, so it is not an `Adapted` method, whose `adaptation/` objectives read inputs only.
The `TAFAS` protocol belongs with `Prequential`.
It first scores the frozen model (`frozen_*`).
Then it walks each client's test windows in time order.
Every target row is read through one function that refuses a row whose time step the stream has not yet observed.
It does not reuse `Prequential` or `Online`.
Those protocols train the whole model on released windows and score each batch as it is predicted.
TAFAS replaces the unobserved part of a window's prediction after its mini-batch adapts.
A window is scored only when its prediction is final.
The protocol collects each client's test batches in a first scoring pass.
It scores stream predictions in a second pass.
Windows must have stride 1 and the forecast channels must equal the input channels.
Each client starts from an identity calibration with zero maps and biases.
The gate output is the input, and the backbone is never updated.

The main-text equations govern the period, loss and prediction adjustment.
The period is `ceil(input_length / f)` for dominant frequency `f`.
The original code supplies a fallback of 24 for the zero bin.
The paper does not define this fallback.
The loss sums partial-target MSE and full-target MSE from the most recent eligible past mini-batch.
It takes one optimizer step after the sum.
Calibration and optimizer state persist through the stream.
Prediction adjustment replaces every still-unobserved portion, including the last window's entire prediction.
The printed appendix uses floor division and excludes the last window, contradicting the main text.
It also places `zero_grad` between `backward` and `step`; the implementation clears gradients before differentiation.
The author code instead performs separate full and partial updates.
These discrepancies are recorded; they do not define the main-text method.

The final mini-batch, cut short by the end of the stream, is not updated when its partial targets have not arrived.
This preserves the paper's causal observation rule.
Each additional optimization step recalculates calibration from the raw window.
Gradients are accumulated only for calibration parameters.
The backbone stays in evaluation mode, and its state is restored after scoring.
The author code runs every source forecaster with per-window mean and standard deviation normalization.
This is the Non-stationary Transformer.
The plain DLinear pilot is a valid backbone for the model-agnostic algorithm.
It does not reproduce that published baseline.
Full source-model selection or a normalization wrapper is outside the one-seed engineering pilot.

The native adapter accepts one shared model, all forecast channels and no packed calendar or target-subset input.
These restrictions are checked during config resolution; the stream additionally rejects nonconsecutive test windows.
Calibration parameters and optimizer state are local to a client stream and are never uploaded.

## M3 source and scoring

M3 sources read the original competition actuals from the `M3C.xls` workbook.
They mark each series' final published horizon as test.
The yearly, quarterly, monthly and other-frequency variants retain their official horizons and category/start metadata.
The four Monash v3 `.tsf` archives were checked against every workbook sequence; all 3,003 agree.
The Mcomp 2.8 archive differs at one observation of N2786.
At position 83, Mcomp has +1200; the workbook and Monash archive have -1200.
Mcomp is therefore not the source used here.
Within each frequency, pooled `SMAPE` equals mean per-series sMAPE because horizons match.
Metrics across frequencies must remain separate because their horizons differ.
Four `M3*-Naive` reference configs score the official held-out folds using the framework's `SMAPE` and `MASE`.
`M3Yearly` persistence is also the paper's Naive2 baseline because yearly seasonality has period 1.
It produces mean-client sMAPE 17.8799.
This matches the paper's Yearly Naive2 average over horizons 1–6 (17.88, Table 13).
The Quarterly, Monthly and Other configs use last-value persistence only.
They are not seasonal Naive2 or paper reproductions.
Their scores are reported as separate frequency results.

## M4 source and competition metrics

M4 sources use all six official frequency groups from the competition repository.
The pinned revision is `6c1067e5a57161249b17289a565178dc7a3fb3ca`.
They also use its `M4-info.csv` metadata.
Counts and horizons are validated from that metadata.
Yearly is 23,000/6; Quarterly is 24,000/8; Monthly is 48,000/18.
Weekly is 359/13; Daily is 4,227/14; Hourly is 414/48.
The info file's numeric `Frequency` is the seasonal period used by MASE; `SP` names the group.
Category and starting-date metadata are preserved per series.
The source notes that these starting dates were added after the competition and does not expose them as model inputs.

The framework's mergeable `SMAPE` and `MASE` scores cover the corresponding M4 metrics.
The pinned `Benchmarks and Evaluation.R` defines OWA.
It is the arithmetic mean of aggregate MASE and sMAPE ratios to corresponding Naive2 errors.
Within a frequency, the horizon is fixed.
The mean over forecast points therefore equals the mean series horizon-averaged score.
Across frequencies, the official result weights each series equally.
It weights the six fold means by their series counts, not forecast points.
Naive2 first runs the official seasonality test.
The test requires seasonal period `m`, at least `3m` observations and a 1.645 ACF threshold.
Seasonal series are multiplicatively decomposed.
Naive forecasts the adjusted series, which is then reseasonalized.
Nonseasonal series use the naive forecast.
The reference script requires R `forecast` 8.2.

The pinned repository also releases `Point Forecasts/submission-Naive2.rar` and `Evaluation and Ranks.xlsx`.
The extracted forecast archive has all 100,000 unique IDs and the expected per-frequency horizons.
Against the pinned train/test files, sMAPE and MASE match the official workbook at all six frequencies.
They also match overall at the workbook's printed precision.
The workbook's Weekly Naive2 sMAPE is 9.161.
A later N-BEATS supplement prints 9.191 for that row.
The competition's pinned workbook is the score authority here.

KairoTS OWA must score each frequency against its matching Naive2 reference.
It must aggregate six per-frequency means by series count for the overall competition result.
A single-fold OWA must not be presented as the overall score.

## M5 source and WRMSSE

`M5` uses the official competition's 30,490 product-store series and 28-day actual holdouts.
Its `fold` config field selects fold-specific weights.
The raw archive also retains the calendar and selling-price files.
It is pinned to the Mcompetitions-linked shared dataset.
The official `weights_validation.csv` and `weights_evaluation.csv` define per-series dollar-sales weights.
This avoids independently reconstructing the weighting period.

`M5WRMSSE` computes RMSSE against training differences after the first positive sale, as in the M5 evaluation R script.
It aggregates forecasts from the bottom product-store level to all 12 official levels.
It applies each level's released series weights.
Then it equally averages the 12 level scores.
This is the point-forecast WRMSSE, not the uncertainty track's WSPL.
The source presents bottom-level series as one multivariate client.
The complete hierarchy can be scored in one pass.
The paper is Makridakis et al.'s “M5 accuracy competition: Results, findings, and conclusions.”
It appeared in *International Journal of Forecasting* 38(4), 1346–1364 (2022).
Its DOI is 10.1016/j.ijforecast.2021.11.013.
The Competitors' Guide and competition's `Estimate WRMSSE.R` provide scoring and file-level details.
The `M5/TableB-Naive.json` reference config repeats each product-store's last training observation for 28 days.
It then aggregates bottom-up.
Its official evaluation fold WRMSSE is 1.7520099.
This matches the paper's Appendix B Naive average of 1.752 to reported precision.
The validation actuals give 1.4638557.
They remain a separate public-fold score, not a substitute for the final result.

## iTransformer source notes

The forecasting implementation follows the paper's inverted-token architecture.
It uses RevIN by default, matching the paper's experimental setting.

The pinned author implementation adds a final encoder LayerNorm absent from the paper architecture.
KairoTS follows the paper algorithm and omits that normalization.

The original iTransformer repository implements forecasting.
KairoTS does not add task heads from the separate TSLib adaptation.

The paper also reports inverted Flashformer, Flowformer, Informer and Reformer variants in its generality experiments.
KairoTS exposes them as separate forecasting models and shares their inverted embedding, encoder and RevIN layers.
The variant repositories add a final encoder LayerNorm, which these models preserve.
The iInformer model uses the author's factor default of one.
The iReformer model matches the author's bucket size four, four hashes and noncausal attention.
It uses MIT-licensed attention code from `reformer-pytorch` 1.4.4 at `models/iReformer.py`.

## PiXTime source notes

PiXTime (arXiv:2601.05613v2) has local modules (Patch Embedding, VELinear, Projection Head).
Its shared modules sit under `shared.` (VE Table, Auxiliary Encoder, Target Decoder).
The `PiXTime` strategy sends only the shared modules, so nodes may differ in look-back, horizon, patch length and auxiliary channels through client groups.
Each node draws its local modules from `runtime.seed + client_id` (`Strategy.initial_client_state`).
The VE Table is pre-allocated with `table_size` rows (official 900) and `categories` names its rows, so a node's auxiliary channel finds its category by name.
A channel outside `categories` trains a temporary node-local embedding instead of growing the shared table, which keeps the shared shapes fixed.
`DealtWindows` gives every client the whole series and deals its train windows, as the official `fl/partitioner.py` does.
The scaler fits the whole train period, and every client is tested on the full test period.
`source.every` keeps every n-th step, for the coarse (`syn`) nodes of Table 4.
The official code tests after the last epoch, so the reproduce configs set `evaluation.interval` to the round count.
The official repository has no federated driver; the federated configs assume 10 rounds and no learning-rate decay.

## TimeFFM source notes

TimeFFM (arXiv:2405.14252v4) aligns patches per channel and adapts GPT-2 with text prototypes.
The paper links no code; the unofficial `yuppielqx/Time-FFM` repository was used only to cross-check the prompt attention.
Its global modules sit under `shared.` (alignment, prototype projection, prompt attention), and the `TimeFFM` strategy sends only those.
The GPT-2 backbone is frozen and excluded from the state dict, so it is never sent or averaged.
It is reloaded per process, and loading tolerates its absent keys because PyTorch still descends into the frozen submodule.
Each node keeps its own prediction head (`head.`), drawn from `runtime.seed + client_id`.
The paper's orientation has the prototypes query the patches, while the unofficial code swaps the roles; KairoTS follows the paper.
The reproduce configs use one client per dataset because KairoTS sources do not yet concatenate the eight domains into one federation.
The paper's cross-domain oversampling ratios and its cumulative-batch schedule are not implemented.
