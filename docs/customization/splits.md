# Splits

A split policy turns each client's data into train, validation, and test windows.
Series use `(start, target)` positions.
Panel data use local sample indexes.

**Copy:** `src/kairots/data/splits/CompleteWindowRatio.py` (series) or `Predefined.py` (panel)

```mermaid
flowchart LR
    data{"test period"} -->|the end of the data| time["By time: earlier trains, later tests"]
    data -->|the dataset defines it| official["Official folds: the dataset's own train and test"]
    data -->|rotates| folds["Cross-validation: every chunk tests once"]
    data -->|new clients| unseen["Held-out clients: some never train"]
```

| Family | Split | Data | Rule |
|---|---|---|---|
| By time | `CompleteWindowRatio` | series | target periods cut at `ratios` of each client's rows; windows never cross a timestamp gap |
| By time | `TaskWindowRatio` | series | `CompleteWindowRatio` inside ordered time segments (`task_ranges`, or `base_length` then `task_length` rows); windows never cross a segment boundary |
| Held-out clients | `Grouped` | series | `CompleteWindowRatio`, but a seeded `unseen_ratio` of clients never trains and is scored as `unseen_*` |
| Official folds | `Predefined` | panel or series | keeps the official train/test folds; validation comes from train: `validation_ratio` of each class (panel, seeded) or the last share of the fold (series) |
| Official folds | `HistoricalValidation` | series | `Predefined` with TSLib's validation windows, which overlap the training fold |
| Cross-validation | `KFold` | panel | cuts the training fold into `folds` contiguous chunks; `test_fold` tests, the next chunk validates and the rest train |
| Cross-validation | `CSDIFiveFold` | panel | CSDI's five patient-level folds of PhysioNet, with held-out validation |
| By time | `ClassTimeRatio` | panel | inside each client and class, the earliest samples train and the last `test_ratio` test (floored, at least one); one sample dropped at each cut; no randomness |
| Official folds | `TestFold` | series | tiles official test and held-out validation folds; trains on earlier windows, or with `last_train_window` on one window that ends at the train cut |

`Predefined.split(*, samples)` gets one row per sample with `fold` and `label`.

## Contract

| Member | Purpose |
|---|---|
| `Config` | `input_length`, `output_length`, `offset_length`, `ratios`, `cut`, `min_windows`, ... |
| `split(*, frame, ...) -> dict[str, list[tuple[int, int]]]` | windows per split |
| `shared_cut_dates(...)` | optional; one calendar cut for all clients (`cut="shared_calendar"`) |

Target periods of different splits must not overlap.
A client with fewer than `min_windows` in a split is excluded, and the reason is recorded in the run manifest.

## Select it

```json
"data": {"split": {"name": "CompleteWindowRatio", "ratios": [0.7, 0.1, 0.2]}}
```

The default is train/test 80/20 with no validation.
The `ratios` are 0.8, 0, and 0.2.
`TestFold.validation_windows` and `Predefined.validation_ratio` are both 0.
The final round is reported.
A validation share, as above, turns on the best-checkpoint pick.
Anomaly configs set `validation_ratio`, because their threshold is calibrated on validation scores.

`TaskWindowRatio.task_ranges` accepts ordered, nonoverlapping half-open row pairs `[first, last]`.
When supplied, these override the uniform segment lengths and exclude rows outside the ranges.
An explicit range beyond the data is an error.
Use identical ranges in `training.name = "TimeSegments"`, one per period.
