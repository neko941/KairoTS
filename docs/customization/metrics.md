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

`MASE` scores absolute error against the history's mean seasonal difference.

`WRMSSE` is a family and is not selectable.
It sums bottom-level forecasts into a hierarchy represented by a summing matrix.
Each row has one weight, level, and RMSSE scale (`HierarchyContext`).
The metric averages the per-level weighted RMSSE.
A subclass supplies that context through `prepare_context`.
`M5WRMSSE` is the WRMSSE configured for the M5 Accuracy competition.
It compares one 28-day forecast against the official per-series RMSSE scales and weights.
It sums the product-store forecasts to all 12 hierarchy levels.
It computes each level's weighted score and averages the 12 scores equally.
It requires the complete M5 bottom-level series as one client.
Use it with `M5` and set `fold` to `validation` or `evaluation`.
`configs/reproduce/M5/TableB-Naive.json` is the parameter-free last-value benchmark.
Its final-fold score is 1.7520099.
This matches the M5 paper's Appendix B Naive WRMSSE of 1.752 to the table's printed precision.

`M4OWA` reports the M4 sMAPE/MASE average relative to the pinned Naive2 baseline for one frequency fold.
It is test-only.
The overall competition OWA combines the six fold means weighted by their series counts.
A single-fold value is not the overall score.
`M4OWA` checks that the configured source seasonality and horizon match the corresponding M4 reference.
`overall_owa` combines six pairs of per-fold `pooled_smape`/`pooled_mase` values into the overall score.

## Contract

| Member | Purpose |
|---|---|
| `ROLES`, `TASKS`, `NEEDS`, `DIRECTION` | required for a metric role (see [Customization](index.md#where-a-component-can-be-used)) |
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
