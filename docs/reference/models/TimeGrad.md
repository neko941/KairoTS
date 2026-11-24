# TimeGrad

Rasul et al. wrote “Autoregressive Denoising Diffusion Models for Multivariate Probabilistic Time Series Forecasting.”
It appeared at ICML 2021 as arXiv:2101.12072v2.
The implementation is in `src/kairots/models/TimeGrad.py`.
Its residual network is in `src/kairots/models/TimeGrad.py` (`_Residual`).

## Equation-to-code map

| Operation | Implementation | Axes / evidence |
|---|---|---|
| Lagged target features and autoregressive LSTM state | `TimeGrad.recurrent_features`, `TimeGrad.forward` | channel-major lags and causal time axis; `test_timegrad_lags_are_strictly_causal_and_channel_major`, `test_timegrad_prediction_ignores_future_observations_and_scales_context_mean` |
| Forward diffusion and summed noise-prediction objective | `TimeGrad.training_loss` | prediction steps × target channels; `test_diffusion_objective_sums_vector_coordinates`, schedule checked in `test_timegrad_prediction_ignores_future_observations_and_scales_context_mean` |
| Reverse diffusion and joint sample trajectories | `TimeGrad.forward`, `TimeGrad.predict_noise` | output `[batch, horizon, target_channel, sample]`; `test_timegrad_prediction_ignores_future_observations_and_scales_context_mean` checks the output contract and future-observation isolation; the pinned author source is recorded below |

The paper configuration uses KairoTS's `Random` initializer.
It preserves each module's native PyTorch initialization.
The config specifies no separate initialization scheme.

## Model and paper configuration

TimeGrad predicts a joint distribution one step at a time.
An LSTM receives lagged target values, entity embeddings, and known calendar features.
Its state conditions a diffusion network that predicts noise for the current multivariate target.
Generated samples are fed back to the LSTM to produce the next step.
Training samples a diffusion step and Gaussian noise, then minimizes the paper's prediction-window squared noise error.
Inference reverses the diffusion process for each time step.
It retains joint trajectories for CRPS and CRPS-sum scoring.

The paper's main experiment uses context length equal to the prediction horizon and batch size 64.
It uses Adam with learning rate 0.001 and 100 diffusion steps.
The beta schedule is linear from 0.0001 to 0.1.
The model is a two-layer LSTM with 40 hidden units and 100 sample trajectories.
It uses a validation period equal in size to the test period to select the training duration.
Table 2 reports means and standard errors over ten runs.

### CRPS-sum normalization

Section 4.1 defines CRPS-sum by first summing each sampled forecast and target across all series.
It computes CRPS for that aggregate and averages over the forecast horizon.
The section gives no normalization.
The pinned official notebook is `examples/Time-Grad-Electricity.ipynb`.
It reports `m_sum_mean_wQuantileLoss` from GluonTS's `MultivariateEvaluator`.
The evaluator uses `target_agg_funcs={"sum": np.sum}` and quantiles 0.05 to 0.95.
It averages the summed series' quantile losses over the 19 levels.
Each loss is divided by the summed absolute target.
The notebook output is 0.0201.
Table 2 reports `0.0206 ± 0.001`.
`metrics/CRPSSum.py` computes that quantity; the raw sample CRPS of the sum is in the thousands on Electricity.

The pinned author Trainer fills omitted training settings with 100 epochs and 50 batches per epoch.
It uses Adam weight decay `1e-6` and OneCycleLR with maximum rate `1e-2`.
The paper's explicit batch size 64 and base learning rate `1e-3` take precedence over the Trainer defaults.
The paper does not state the validation selection score.
The KairoTS paper preset selects the lowest validation CRPS-sum, the Table 2 metric.
It reports final-epoch results separately.
The author Trainer instead uses validation denoising loss and does not select a checkpoint.
The benchmark record makes this difference explicit.

The active representative matrix's candidate cell is the Table 2 Electricity row.
It covers 370 hourly series, 5,833 training steps, and 24-step context and forecast.
The reported CRPS-sum is 0.0206 ± 0.001.
The pinned author settings use lags `[1, 24, 168]` and hourly/weekday Fourier features.
These are four calendar channels and give 192 history rows including lag context.
`ElectricityNIPS` reads the released 370-series archive.
[archive](https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/442bd4ffffa4a0fcf9ae7aa25db9632fbe58a7ea/datasets/electricity_nips.tar.gz)

The archive is at revision `442bd4ffffa4a0fcf9ae7aa25db9632fbe58a7ea`.
Its SHA-256 is `b80a63a4963f487dc3b2a3be8cb17b3c1e54f71fddae9b5a12967b38c990c4cf`.
It reconstructs the pinned GluonTS `MultivariateGrouper` rules.
Train series align to the earliest start and use each series' mean for left/right padding.
The rolling test series use zero for left padding.
The source checks exact train/test overlap, channel IDs, seven complete rolling dates, and test overlap.
It does these checks before writing the prepared multivariate timeline.
These grouping defaults are pinned to the official GluonTS 0.8.0 grouper source.
[GluonTS 0.8.0 grouper source](https://raw.githubusercontent.com/awslabs/gluonts/v0.8.0/src/gluonts/dataset/multivariate_grouper.py) This is an explicit omission setting.
The TimeGrad setup's `gluonts>=0.8.0` does not establish the authors' exact installed version.

The real-archive preparation produced 5,833 train rows followed by 168 test rows.
It produced 5,450 train windows and seven each for validation and test.
The seven validation windows end at the training cutoff; the seven test targets use the released rolling dates.
This verifies input construction and split counts.
Exchange is another paper dataset.
It has 8 business-daily series, 6,071 training steps, and horizon 30.
The checked-in example uses its frequency-specific inputs.
It does not use the paper dataset release or split.

`configs/reproduce/TimeGrad/Table2-TimeGrad.json` is the paper preset.
It uses the pinned GP-Copula archive, 192 history rows, and 24-step targets.
It uses seven validation and seven rolling test windows and batch size 64.
Each epoch has 50 batches sampled with replacement from eligible train windows.
It uses 100 epochs, the approved author schedule omissions, and 100 trajectories.
It selects by validation CRPS-sum.
Run ten seeds before comparing its mean and standard error with Table
2. The checked-in `configs/examples/sample_forecasting/ExchangeRate-TimeGrad.json` remains an engineering example.
   It reads the separate TSLib ExchangeRate CSV.
   It uses a 32-step input (30 context steps plus lags 1 and 2) and spaced windows.
   It is not the paper preset.

## Paper and author-code differences

The method ledger records the full equation-to-code audit and pinned author reference.
The pinned reference is [`zalandoresearch/pytorch-ts` commit `7860c969`](https://github.com/zalandoresearch/pytorch-ts/tree/7860c9693d55b5c086867477cc33c89485ed0167).
Among the audited differences, the author trainer uses fixed epochs and final weights.
The paper specifies validation-based epoch selection.
The selected benchmark protocol follows the paper; final-epoch metrics may be retained as a separate diagnostic.
The PI confirmed this choice on 2026-11-12.
The paper explicitly states validation-based training-duration selection.
The pinned trainer's fixed-epoch behavior is a separate historical protocol.
The paper does not give a maximum epoch count or patience.
The PI approved the use of pinned author settings for omissions.
The paper preset uses the Trainer's 100-epoch default as its search cap.
It does not add a patience rule.
The paper also omits some frequency-dependent lag and projection details.
The benchmark records the approved pinned author settings used for those omissions.
The pinned author frequency helpers specify business-daily Exchange covariates as weekday/day-of-year Fourier features.
They use lags `[1, 2]`.
They specify Electricity as hour/weekday Fourier features with lags `[1, 24, 168]`.
`data.calendar.features` supports the author's dynamic Fourier period (`max(field) + 1`).
It does not substitute TSLib's normalized scalar feature.
A focused formula test covers leap-year dates.
The engineering config uses the Exchange features but still uses TSLib's different dataset release and window protocol.

The ten-seed ElectricityNIPS run completed with the declared seeds 2021–2030.
The paper does not report its random seeds.
Validation-selected test CRPS-sum was `6263.0406 ± 155.8759` (mean ± sample standard error).
Final-round test CRPS-sum was `6324.9470 ± 264.8204`.
These raw values do not match Table 2's `0.0206 ± 0.001`.
The implementation retains the explicit raw paper formula.
It does not claim a numerical reproduction.
The paper gives no normalization that reconciles the reported table scale.
Per-seed scores:

| Seed | Selected round | Selected test CRPS-sum | Final test CRPS-sum |
|---:|---:|---:|---:|
| 2021 | 60 | 7327.1055 | 8521.6387 |
| 2022 | 77 | 6534.1011 | 6557.1758 |
| 2023 | 70 | 6423.8525 | 6186.9736 |
| 2024 | 75 | 5609.6069 | 5758.7383 |
| 2025 | 36 | 6261.6904 | 6603.7476 |
| 2026 | 84 | 5873.4219 | 5732.9121 |
| 2027 | 82 | 6530.9048 | 6237.1460 |
| 2028 | 81 | 5850.2090 | 6071.7617 |
| 2029 | 44 | 5900.9102 | 5888.7358 |
| 2030 | 31 | 6318.6040 | 5690.6406 |

## Execution acceleration — 2026-11-12

The run uses all four RTX 4090 GPUs in parallel.
Seeds 2021–2030 remain the predeclared schedule, with one run record per seed; the paper configuration is unchanged.
Partial progress is not a paper score.
Compare selected-validation results with Table 2 only after all ten runs complete.
