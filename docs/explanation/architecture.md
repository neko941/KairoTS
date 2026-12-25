# Architecture

## Repository

```text
configs/reproduce/<paper>/Table<N>[-<Model>][-<Dataset>].json   one table on one dataset; sweep x seeds
configs/examples/<task>/                feature demos and unpublished settings
docs/                                   this site (Sphinx + MyST)
scripts/                                format, docs, smoke, clean, check_style
src/kairots/                            the package
tests/unit|integration|ray/             fast checks, full runs, Ray parity
datasets/  runs/  tmp/                    data, run outputs, scratch (all untracked)
```

## Package

| Path | Role |
|---|---|
| `registry.py` | finds selectable classes by file name, reads their constants with `ast`, imports only the chosen one |
| `config/schema.py` | `Experiment`: one namespace per owner, plus the optional `reproduces` block (paper, table, cells and their printed values, code commit) that marks a config as a paper reproduction, each resolved to its component's nested `Config`; fills model shape fields from the data and the task's default loss and metrics; `groups` (per-group `data`, `model` fields and `client_model`, resolved by `member`) and `client_model` |
| `tasks/` | task semantics: `Forecasting`, `ProbabilisticForecasting` (quantiles), `LikelihoodForecasting` (Gaussian density), `Classification`, `Imputation`, `AnomalyDetection`, `Control` (one action per horizon step, the horizon's prices are the target), `Generation` (DDPM synthesis: the noised window plus a step channel in, the noise out; `sample` runs the reverse process); each declares `HEAD`, `RECONSTRUCTS`, `LOSS`, `METRICS` (and `PROTOCOL` when not `Frozen`) |
| `data/sources/` | one file per dataset; `ETDataset.py`, `M3.py` and `M4.py` select shared variants through config fields; structure kinds provide `Multivariate.py`, `Panel.py`, `Collection.py`, `SpatioTemporal.py`, `Hierarchical.py` and `Irregular.py` |
| `data/combined/` | optional `data.source.combine`, which rearranges or joins datasets before clients are formed: `RowConcat`, `ColumnConcat`, `NodeConcat`, `FeatureJoin` |
| `data/_download.py` | the only download code: mirrors, retries, resume, sha256, safe extraction |
| `data/partitions/` | rows → clients: `PerFile` (one series file per client), `IID` (samples dealt at random), `Dirichlet` (label-skewed samples), `PerNode` (one client per sensor of a spatio-temporal source) |
| `data/splits/` | train/validation/test: `CompleteWindowRatio` (series windows), `TaskWindowRatio` (the series ratio split inside each time-segment task), `Predefined` (official folds: panel samples or series windows), `Grouped` (ratio split plus a seeded share of held-out clients that never train and are scored as `unseen_*`), `TestFold` (forecast the official test fold from the history before it, M4) |
| `data/stores/Parquet.py` | prepares clients once under `datasets/<Family>/prepared/<data_key>/`; workers get a `ClientRecord` and load lazily |
| `data/views/` | batches from windows: `(start, target)` for series, `(sample, label)` for panel data; `Offline` (shuffled), `Ordered` (time order, for streams) |
| `augmentations/` | optional `data.augmentation` on training inputs only: `Jitter` |
| `scalers/` | `Standard`, fitted on each client's train portion; `Identity` (no scaling) |
| `models/<Model>.py` | a recipe with its body and task heads (a head owns its task's parts) (`DLinear`: forecasting, classification, quantile and Gaussian likelihood heads; `RNN`, `LSTM`, `GRU`: PyTorch recurrent baselines for forecasting and classification; `SegRNN`, `RWKVTS`: segment-recurrent and RWKV-5 forecasting; `CGMambaNet`: CNN, GCN, Mamba2 and BiLSTM seizure prediction; `TimesNet`: one body for forecasting, reconstruction and classification; `Naive`: last value, no parameters; `Naive2`: the M4 seasonally adjusted naive benchmark, read from a padded whole-history input; `ESRNN`: Smyl's exponential smoothing and dilated LSTM hybrid, fitted once on every series' last training window; `ETS`: automatic exponential smoothing state space models chosen by AICc per series; `TiDE`: reads calendar and past-observed covariates; `XGBoost`: booster bytes in a uint8 buffer; `SplitNN`: one bottom model per channel-owning party and a top model at the label party; `GRUD`: a GRU with input and hidden-state decay that reads the masks and time channel of an irregular panel; `CfC`: a closed-form continuous-time cell that reads the masks and time channel of an irregular panel; `Policy`: an MLP from a window's history to action logits for every horizon step; `Denoiser`: an MLP noise predictor over the flattened window with a sinusoidal step embedding); a model may declare `TASKS`, `STRATEGIES` (strategies that never average it) and `COVARIATES` (it reads the covariate layout of `tasks/Forecasting.py`) |
| `layers/` | building blocks shared by two or more models (`Recurrent.py`, `RevIN.py`, `TemporalLinear.py`, `PositionalEmbedding.py` with `sinusoid`, `FeedForward.py`, `SeriesDecomposition.py`, `DataEmbedding.py` with `token_convolution`, `SmoothedRecurrent.py` for ESRNN and ESRNNBatched, `HistogramTrees.py` for XGBoost and FFORMAStyle); a block stays in its model's directory until a second model needs it, except inverted-attention variants share `layers/InvertedTransformer.py` |
| `kernels/` | optional GPU kernels (`wkv5` Triton + verbatim `bfloat16` CUDA JIT for `RWKVTS`, `mamba2` Triton scan for `CGMambaNet`) with automatic pure-PyTorch fallback on CPU, missing backends, or active dispatch modes (`FlopCounterMode`) |
| `learners/` | local fitting: `Gradient`; `Stateless` (no optimizer, 0 epochs) for parameter-free models such as `Naive`; `Estimator` (one native `model.fit` per epoch: XGBoost, and `ESRNN` and `ETS`, which fit through `layers/FittedSeries.py` and forecast the series they fitted); `Reinforce` (policy gradient on `environments/Battery.py` rewards) |
| `environments/` | decision problems with `reset`/`step` on batched tensors: `Battery` (arbitrage against a load-driven price, charge limits, no randomness) |
| `initializers/` | `base.py` holds the `INITIALIZERS` name table (`torch.nn.init`); policies (`Random` default: constructor values, seeded, model-independent `Average`, `Rules`, `Pretrained` from a saved run's checkpoint) applied once to the canonical global model |
| `schedulers/` | top-level `scheduler`: `Constant` (default), `Cosine`; stepped once per client update, state in `ClientState.scheduler_state` |
| `optimizers/` | nested optimizer configs build `Adam`, `AdamW`, `RMSprop` or `SGD`; weight decay and momentum are configurable; learning rates remain on the learner or adaptation protocol |
| `metrics/` | objectives and mergeable scores declare `ROLES` (`loss`, `metric`, or both), `TASKS` and `NEEDS`; `_history.py` gives a metric that NEEDS them each window's scales, history means and seasonal naive `benchmark` forecast; `_point.py` holds the sums the point measures share |
| `strategies/` | families `Traditional` (`FedAvg`, `FLwF2` (two frozen classification teachers, previous client model in client state), `ZeroShot` (complete DLinear checkpoint; optional source config reuses or trains a source run before scoring, no target jobs or messages), `SCAFFOLD`: control variates in the downlink, uplink and `ClientState.extra`, `FedBABU`: the head stays at its start and only the body travels, scored after fine-tuning, `Centralized`, `SplitNN`: vertical split learning on one aligned timeline, cut-layer traffic billed), `NonFederated` (`LocalOnly`; `Transfer`: local fine-tuning of a pretrained model with `frozen` parameter patterns) `Personalized` (`Ditto`; `APFL`: each client scores `alpha * v + (1 - alpha) * w`), `Decentralized` (`DFedAvg`, gossip in `exchange`), `Heterogeneous` (client models; `FML`: classification, a private client model and a shared meme model, mutual distillation; its `PartialTraining` branch, a per-element mean over holders, with `Sliced` (width strategies accept every model that inherits `Sliceable`; `HeteroFL`: width-shrunk submodels sliced by layer names; `FederatedDropout`: random fixed-size submodels; `FedRolex`: a rolling window; `FjORD`: a width drawn every local step, nested; `eFD`: FjORD's extended Federated Dropout baselines; `DepthFL`, `ScaleFL`: depth cut at the CNN's early exits, with exit self-distillation; `NeFL`: width and skipped Transformer layers with per-submodel step sizes and norms) and `Masked` (`FedPMT`: frozen groups; `FedGSE`: zeroed pruned positions and selected-only uplinks)), `Quantized` with `RealQuantized` (`FedPAQ`: lossy update codec, billed by `Message.encoded_bytes`) and `FakeQuantized` (quantize-dequantize local training; `QATFL` inherits both) and the local-objective `Proximal` (`FedProx`; `DFedProx` combines it with `Decentralized`, clashes fail at import); a strategy may declare `TASKS`, `MODELS` and `SOURCES` (what it runs on); private per-client parameters travel in `ClientState.model_state` |
| `topologies/` | peer maps for decentralized strategies: `FullyConnected`, `Ring` |
| `evaluation/` | `populations.select` supplies seen/cross-dataset and unseen-client IDs and phases to every scoring protocol; `Frozen` scores the global model per phase, per client and pooled (hooks `start_client`, `predict`), and with `finetune_epochs` also after each client fine-tunes it (`finetuned_*`); `ACI` wraps one frozen point or quantile forecaster with sequential scalar calibration; `AgACI` aggregates multiple ACI intervals with independent lower/upper BOA learners; `Calibrated` adds anomaly thresholds and `WindowCalibrated` applies them to whole-window scores; `Ranked` scores the raw anomaly scores without a threshold; `Adapted` runs test-time adaptation on the test phase and reports the frozen scores as `frozen_*`; `Prequential` scores the test stream test-then-train (with `frozen_*`); `TAFAS` adapts gated calibration modules around the frozen model on the test stream's partially observed targets (with `frozen_*`); `BottomUp` replaces every series' forecast by the sum of its bottom members' (hierarchical sources); `Generative` samples as many windows as each client's strided real windows and scores the two sets (MMD, Wasserstein, ACFError, CorrelationError, DiscriminativeScore, and TSTR and DCR against the train windows; a config adds the stylized facts of returns KurtosisError, VolatilityClusteringError, LeverageError, VaRError and ESError) |
| `training/` | `Offline` (implicit or explicit full-training-split selection); `ClassIncremental` (disjoint classification releases and checkpointed replay, inheriting the non-selectable `Continual` base); `TimeSegments` (consecutive forecasting tasks cut by time, with the same replay); `Stream` (every round brings new windows, forecast before they are learned); `Online` (evaluation-time stream updates after targets are observed, optionally replay). Worker batching, optimizers and local fitting are shared |
| `replay/` | replay buffers for `Online`, `ClassIncremental` and `TimeSegments`: admission, eviction and sampling; `Reservoir` (uniform over the stream, bounded capacity) |
| `adaptation/` | test-time adaptation methods for `Adapted`: each gives the parameters it updates and an unlabeled objective; `TENT` (normalization affine, prediction entropy) |
| `runtime/` | orchestrator, worker, state, seeds; `executors/Serial` and `executors/Ray` |
| `analysis/` | one table across runs: `python -m kairots report [ROOT]`; grouped mean ± std over completed runs |

Each worker retains at most eight recently used client arrays.
Evicted values and split metadata can be reconstructed from the prepared store.
Ray sends one small `ClientRecord` object reference per client to each actor.
The array stays in the prepared store until that actor loads it.

### Loss landscape

`python -m kairots landscape RUN_DIR` rebuilds a saved run.
It uses the resolved config, prepared store, and `final.pt` checkpoint.
It measures train-window loss by default.
`--checkpoint best_val` selects the best-validation checkpoint.
`--phase validation` selects validation windows.
Test windows require `--allow-test`.
The analysis writes `landscape.npz` and `landscape.json` under `RUN_DIR/analysis/`.
`landscape.npz` contains the coordinate grid, pooled surface, and one surface per client.
`landscape.json` contains the configuration, center loss, and pooled and per-client Hessian sharpness estimates.
A run with client parameters (`final_clients.pt`: Ditto, LocalOnly) adds each client's loss along a line.
The line runs from the global model to that client's model (`interpolation_client_<id>`).
With the `analysis` extra installed, it also writes a 1D line or a 2D contour (`landscape.png`).
A two-direction grid also gets a 3D surface (`landscape_3d.png`).
The surface uses loss as height.
The 2D and 3D views reuse one grid.
`analysis/landscape/one_d.py`, `two_d.py`, and `three_d.py` own each view.
`common.py` shares run loading, sampling, loss, and Hessian calculations.
No extra training logs are needed: checkpoints, resolved config and prepared data are sufficient.
A training trajectory would also need intermediate model checkpoints.
This analysis does not currently collect them.
`--points`, `--span`, `--dimensions`, `--max-windows`, `--iterations`, `--samples` and `--seed` control the calculation.

## Data shapes

| Kind | Stored rows | Values in memory | Window |
|---|---|---|---|
| Series | `date` + channels (+ `fold`, `label`) | `[steps, channels (+ label)]` | `(start, target)` |
| Panel | `sample, step, fold, label` + channels | `[samples, steps, channels]` | `(sample, label)` |

Split windows are stored as inclusive `[first, last]` ranges in `splits/<split_key>/summary.json`.

## Contracts

- `Message` payload bills tensor `nbytes` plus four bytes per scalar.
  It bills `encoded_bytes` when a codec compressed the payload; the tensors then hold decoded values.
  Job state is not billed.
  The round and run summary report uplink compression ratio.
  It is uncompressed payload bytes divided by billed uplink bytes.
  The run summary also totals each direction separately.
  A zero-byte uplink has no ratio.
- Client data is cached once per worker.
  Ray actors live for the whole run.
  The round broadcast is put once per round.
- Set `runtime.device` to `multi_cuda` to use every visible CUDA GPU; use `CUDA_VISIBLE_DEVICES` to select the cards and expose at least two.
  It runs on the Ray executor, also when the config names Serial, and clients train in parallel.
  Each worker holds an even share of the GPUs, at most one, and the run's config records it as `num_gpus`.
  Set `num_workers` to the GPU count for one GPU each (the default 2 suits two GPUs), or `num_gpus` for another share.
  Every job carries its own seed and results return in job order, so it matches a Serial run on one GPU where CUDA's operations are deterministic.
  Name the Serial executor with one worker (`"name": "Serial", "num_workers": 1`) to split each batch across the GPUs in one process instead.
  That mode needs Frozen evaluation and a Gradient or Estimator learner.
  Its Gradient training reduces gradients onto the first GPU and runs the optimizer there.
  Native estimators keep their own fitting device, so OLS still fits on CPU.
  Validation and test use the same parallel forward path and score the full batch on the first GPU.
  Batch normalization uses each replica's shard during training and keeps running statistics from the first replica.
- Seeds and logical job IDs stabilize random draws and scheduling.
  Exact repeat or Serial/Ray parity is expected only when the selected backend operations are deterministic.
  Current parity checks pin CPU thread counts.
  CPU and CUDA are not promised bitwise equality because their floating-point kernels and reduction orders differ.
  Cross-device comparisons use task metrics and explicit numeric tolerances.
  The resolved run config records the device request and resource reservation.
- With a validation split, the best checkpoint minimizes the validation loss of what clients are scored with.
  It uses `personalization_val_pooled_<loss>` when reported.
  Otherwise, it uses `generalization_val_pooled_<loss>`.
  For client groups, it minimizes the client mean.
  Without a validation split, `best_val_round` is null and the final round is the result.
- A non-finite target is an unscored position (imputation masks); every loss and metric skips it.
- Each client `Result.timing` records window/data preparation, fit compute, and total worker seconds.
  `rounds.jsonl` reports data, fit, evaluation, aggregation, transport and wall seconds.
  Serial client timings are summed; Ray uses each phase's maximum client duration.
  Transport is the executor-time residual after worker time.
  It includes queueing and scheduling, so it is not a pure network measurement.
- `Worker.update` rejects any training schedule that selects windows outside that client's train split.
  Evaluation receives one named phase at a time.
  Adaptation predictions receive inputs only.
  Prequential target observation follows prediction.


## Conditional diffusion

`Denoising` fits `model.training_loss(batch_x, target)`, while Frozen scoring calls `model(batch_x)` without targets.
CSDI reconstructs the native observation mask from prepared conditional masks and training targets.
It then draws self-supervised masks.
Historical masks come exclusively from the current training batches.
Known test patterns contain masks, never held-out values.
Optional elapsed-hour covariates preserve irregular timestamp spacing.

TimeGrad's recurrent features use positive lags only.
Training teacher-forces prior prediction steps; sampling appends each generated joint vector to its own history.
The sample axis is preserved through inverse scaling, marginal CRPS and CRPSSum.
CSDI's normalized CRPS uses nineteen quantiles and the median supplies point MAE.
`CompleteWindowRatio.stride` spaces eligible windows independently within each split; target periods remain disjoint.
