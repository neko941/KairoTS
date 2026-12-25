# Evaluation

An evaluation protocol decides how the trained model meets the validation and test windows.
It says what is scored, and whether anything may still change during the test phase.
Select it with `evaluation.name`; the default is the task's own protocol, or `Frozen`.

**Copy:** `src/kairots/evaluation/Frozen.py`

## Protocols

```mermaid
flowchart LR
    evaluation["evaluation"] --> fixed["Nothing changes at test time"]
    evaluation --> stream["Something changes at test time"]
    fixed --> frozen["Frozen"]
    fixed --> anomaly["Anomaly thresholds"]
    fixed --> ranking["Anomaly ranking"]
    fixed --> generation["Generation"]
    stream --> intervals["Prediction intervals"]
    stream --> adaptation["Test-time adaptation"]
    stream --> online["Online learning"]
```

| Family | Protocol | What it scores | What changes during the test phase | Learns from |
|---|---|---|---|---|
| Frozen | `Frozen` | the model's predictions | nothing | - |
| Frozen | `BottomUp` | forecasts of a hierarchy, summed from its bottom level | nothing | - |
| Anomaly thresholds | `Calibrated` | anomalies, one score per step | nothing; the threshold is set before scoring | - |
| Anomaly thresholds | `WindowCalibrated` | anomalies, one score per window | nothing; the threshold is set before scoring | - |
| Anomaly ranking | `Ranked` | how well the anomaly scores order the steps | nothing; no threshold is set | - |
| Generation | `Generative` | sampled windows against real ones | nothing | - |
| Prediction intervals | `ACI` | prediction intervals | the interval's miscoverage level | each target, once observed |
| Prediction intervals | `AgACI` | prediction intervals | the weights that combine several `ACI` intervals | each target, once observed |
| Test-time adaptation | `Adapted` | predictions of an adapted copy | the parameters its `adaptation` method picks | test inputs only, never targets |
| Test-time adaptation | `TAFAS` | corrected forecasts | small calibration modules around the frozen model | targets, as they are observed |
| Online learning | `Prequential` | each batch before the model learns from it | the whole model, through `training/Online` | targets, once observed |

`Adapted`, `TAFAS` and `Prequential` also score the unchanged model and report it as `frozen_*`.
Changes made during the test phase are discarded afterwards.

## Which one to use

The task picks the protocol unless you set one.

```mermaid
flowchart TD
    task{"task family"} -->|Detection| anomaly["Anomaly thresholds"]
    task -->|Generation| generation["Generation"]
    task -->|any other| frozen["Frozen"]
    anomaly -.->|compare scores without a threshold| ranking["Anomaly ranking"]
    frozen -.->|want calibrated intervals| intervals["Prediction intervals"]
    frozen -.->|adapt without retraining| adaptation["Test-time adaptation"]
    frozen -.->|keep training on the test stream| online["Online learning"]
```

Solid arrows are defaults; dashed arrows are choices you make in the config.

## When targets become visible

`Prequential`, `TAFAS`, `ACI` and `AgACI` walk the test windows in time order.
They read a target only after the stream has passed it.

```mermaid
flowchart LR
    window["next test batch"] --> predict["predict"]
    predict --> score["score"]
    score --> wait["wait until its targets are observed"]
    wait --> update["update"]
    update --> window
```

## Contract

| Member | Purpose |
|---|---|
| `Config` | subclass `Frozen.Config`, or `Scoring.Config` for a protocol of its own; set `name` |
| `GROUP` | the protocol's group in the chart above |
| `start_client(*, phase, model)`, `end_client(*, phase, model)` | set up and clean up around one client's windows |
| `predict(*, phase, model, batch_x, windows) -> Tensor` | predictions for one batch |
| `observe(*, phase, batch_x, batch_y, windows)` | what the protocol may read after a batch is scored |
| `evaluate(...)` | the whole phase; override it only when the hooks above are not enough |

`TASKS` and `REQUIRES` limit where a protocol applies, as for every component.

## Select it

```json
"evaluation": {"name": "Prequential", "regime": "Online"}
```

```json
"evaluation": {"name": "Adapted", "adaptation": "TENT"}
```

See [Tasks](tasks.md) for each task's default protocol, [Losses and metrics](metrics.md) for the scores, and [Training](training.md) for the online schedule.
