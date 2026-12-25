# Losses and metrics

The `metrics/` category holds both objectives and reported scores.
Each component declares `ROLES = ("loss",)`, `("metric",)` or `("loss", "metric")`.
Configuration rejects a component used in a role it does not support.

A loss implements `__call__(*, prediction, target) -> Tensor`, returning a batch mean.
The learner trains with `evaluation.loss`.
Validation `pooled_<loss>` selects the best checkpoint, so lower must be better.
Calling a loss does not accumulate metric state.
`evaluation.metric_options` sets a loss or metric's config by name, e.g. `{"BinaryCrossEntropy": {"positive_weight": 2}}`.
`CrossEntropy` takes `class_weights`, one per class, as torch's `weight`.
`Return` is a scoring-only loss because greedy actions have no gradient.

**Loss example:** `src/kairots/metrics/MSE.py`.

A metric scores predictions during evaluation.
It must be **mergeable**.
Per-client accumulators merge into the exact pooled value.
Pooled and mean-client numbers therefore come from one pass over the data.

**Copy:** `src/kairots/metrics/MAE.py`; `metrics/R2.py` shows a phase limit.

`AUROC` is binary and keeps every score and label (exact AUROC is not a sum), merging by concatenation.

A metric can also read what came before each window, by naming it in `NEEDS`:

| Name in `NEEDS` | Shape | What it holds |
|---|---|---|
| `seasonal_scale` | windows, channels | mean absolute seasonal difference of the history (`MASE`) |
| `seasonal_squared_scale` | windows, channels | mean squared seasonal difference of the history (`RMSSE`) |
| `history_mean` | windows, channels | mean of the history (`SMAE`) |
| `running_mean` | windows, horizon, channels | mean of every value up to and including the forecast step (`MSR`) |
| `benchmark` | windows, horizon, channels | seasonal naive forecast from before the forecast starts (`RelMAE`) |

The season is the source's `seasonality`; 1 gives the naive forecast.

Percentage, counting and transformation measures need values on the data's own scale, so set `evaluation.inverse` to true for them.
A measure per series, such as `WAPE`, counts each channel of each client as one series.

`WRMSSE` is a family and is not selectable: a subclass such as `M5WRMSSE` supplies its hierarchy through `prepare_context`.

## Families

`GROUP` names what a metric scores, then how it measures: `"Point forecast > Scaled"`.
The families of `Point forecast` follow [Hewamalage, Ackermann and Bergmeir](https://arxiv.org/abs/2203.10716); the paper covers no other family.

| Family | Measures |
|---|---|
| `Point forecast` | `Scale-dependent`, `Percentage`, `Relative error` (each error over the benchmark's), `Relative measure` (a score over the benchmark's score), `Scaled` (by the benchmark's error on the history), `Counting`, `Transformation`, `Rate-based`, `Correlation`, `Latent` |
| `Probabilistic forecast` | `Distribution score`, `Interval` |
| `Classification` | `Predicted class`, `Likelihood`, `Threshold-free`, `Calibration` |
| `Anomaly detection` | `Threshold`, `Threshold-free` |
| `Generation` | `Distribution`, `Dependence`, `Sample` |
| `Control` | |

`R2` and `NSE` are relative measures because they compare the squared error with that of the mean forecast, as the paper's RSE does.
`Rate-based` and `Correlation` come from the paper's other measures, and `Latent` is not in the paper.
Two pairs in the paper are the same number and share a component: `GMAE` is also GRMSE, and `GMRAE` is also RGRMSE.
Ranking models against each other needs several runs, so it is not a metric here.

| The series | Measures to avoid |
|---|---|
| has zeros or values near zero | `Percentage` |
| has values of -1 or below | `Transformation` |
| repeats values, so the naive forecast is exact | `Relative error` |
| mixes scales across channels or clients | `Scale-dependent` |
| has a trend | those that read `history_mean` |

## Contract

| Member | Purpose |
|---|---|
| `GROUP` | the family, as listed above |
| `ROLES`, `TASKS`, `NEEDS`, `DIRECTION` (`min`, `max`, or `zero` for a signed, report-only score) | required for a metric role (see [Customization](index.md#where-a-component-can-be-used)) |
| `PHASES` | optional; `("test",)` makes a report-only metric |
| `Config` | nested dataclass, `name` first |
| `update(*, prediction, target)` | add one batch to the accumulators |
| `merge(*, other)` | add another instance's accumulators |
| `compute() -> float` | final value; raise `ValueError` with no observations |

Accumulate sums, not means, and keep them as tensors on the batch device; `compute` is the only host sync.

## Select it

Metrics are chosen per phase.
`train` scores the frozen global model on train windows.
Validation runs when the split has validation windows and then picks the best checkpoint.

```json
"evaluation": {"loss": "MSE", "metrics": {"validation": ["MAE"], "test": ["MAE", "R2"]}}
```

A metric whose `PHASES` exclude a phase fails before the run starts.
For example: `metrics 'R2' cannot be selected for the validation phase; it allows ('test',)`.

## Test it

Check that two merged halves equal the pooled value.
Compare the result against a direct formula.
See `test_r2_merges_exactly_and_is_test_only` in `tests/unit/metrics/test_metrics.py`.
