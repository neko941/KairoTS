# Getting started

## Install

KairoTS needs Python 3.14.
To use it as a library in your own project:

```bash
pip install git+https://github.com/neko941/KairoTS
```

To work on KairoTS itself, from the repository root:

```bash
pip install -e ".[dev,docs]" --group tools  # dev: pytest, ruff, pyright; docs: Sphinx; tools: requirements-check
pip install -e ".[analysis]"     # matplotlib for loss landscapes
pip install -e ".[triton,cuda]"  # optional GPU Triton and CUDA JIT kernels
pip install -e ".[signal,search]"   # optional EEG and radio loaders and SearchCast Optuna search
```

`triton` selects `triton` on Linux and `triton-windows` on Windows.
`cuda` installs `ninja` for compiling verbatim CUDA kernels and still requires `nvcc` and a host C++ compiler.
Install the PyTorch build that matches your hardware first if the default wheel does not.

## Data

Sources with published download URLs fetch raw files into `datasets/<Family>/raw/`.
They check each file's sha256 and never modify the raw files.
Weather5K and TinyWeather5K require the WEATHER-5K archive (<https://hkustconnect-my.sharepoint.com/:u:/g/personal/thanad_connect_ust_hk/EZGm7DP0qstElZwafr_U2YoBk5Ryt9rv7P31OqnUBZUPAA>) to be unzipped into `datasets/Weather5K/raw/` by hand; it needs a Microsoft login.
Prepared data goes to `datasets/<Family>/prepared/`.
To prepare it without training:

```bash
python -m kairots prepare --config configs/examples/forecasting/ETDatasetHour.json
```

## Run an experiment

Paper reproductions live under `configs/reproduce/<paper>/`.
Each file covers one table and dataset.
For example, see `configs/reproduce/DLinear/Table2-ETTh1.json`.
Such a file loops over its `runs` and `seeds`; `--run NAME` and `--seed N` select one of each.
Run directories end in a hash of the config; a config whose hash already names a completed run is skipped with a warning.
`--force` runs it again; the new run's directory ends in `-2`, `-3`, and so on.
Feature demos and settings no paper reports live under `configs/examples/<task>/`.
A command-line option `--namespace.field value` overrides any config field:

```bash
# Forecasting: ETTh1 and ETTh2 as two clients
python -m kairots --config configs/examples/forecasting/ETDatasetHour.json --model.name DLinear

# Classification: BasicMotions dealt IID to two clients
python -m kairots --config configs/examples/classification/BasicMotions.json --strategy.iterations 5
```

Each run writes a self-contained directory under `runs/<experiment>/<time>-<hash>/`.
It contains `config.json` and `manifest.json`.
The manifest records raw-file hashes, clients, splits, and exclusions.
The directory also contains `rounds.jsonl`, `clients.jsonl`, and `summary.json`.
It may include `checkpoints/`.

## Separate source fitting and target evaluation

The Python API can fit a source model without exposing its test windows to workers.
It can then evaluate a completed fit artifact on a target query split:

```python
import json
from pathlib import Path

from kairots import Experiment, evaluate, fit

values = json.loads(Path("configs/examples/forecasting/ETDatasetHour.json").read_text())
source = Experiment.from_dict(values=values)
fitted = fit(experiment=source)
target = Experiment.from_dict(values=values)
result = evaluate(experiment=target, source_run=fitted.run_dir)
```

Fitting uses `train` as source data and `validation` as support for checkpoint selection.
Evaluation loads the selected source checkpoint and queries only `test`; target training is disabled.
For TTA, protocols see query inputs without query labels.
Prequential evaluation releases a target only after its prediction.
The run manifest records the phase permissions.
The full CLI `run()` path remains available for combined training and evaluation.

## Runnable examples and expected outputs

These configs demonstrate one supported flow for each task type.
They are engineering examples.
The corresponding method pages list paper-result comparisons and protocol limits.

| Task | Config | Expected run output |
|---|---|---|
| Forecasting | `configs/examples/forecasting/ETDatasetHour.json` | Per-round and final configured forecast metrics; checkpoint files when enabled |
| Classification | `configs/examples/classification/BasicMotions.json` | Per-round and final classification metrics and selected checkpoint |
| Imputation | `configs/examples/imputation/ETDatasetHour.json` | Per-round and final reconstruction metrics, evaluated on the configured missing entries |
| Anomaly detection | `configs/reproduce/TimesNet/Table5-TimesNet.json` | F1 and AdjustedF1 under the explicitly labeled historical threshold protocol |
| Likelihood forecasting | `configs/examples/likelihood_forecasting/ETDatasetHour.json` | Gaussian objective and configured forecast metrics |
| Probabilistic forecasting | `configs/examples/probabilistic_forecasting/ETDatasetHour.json` | Configured distribution/quantile scores |
| Sample forecasting | `configs/examples/sample_forecasting/ExchangeRate-TimeGrad.json` | Sample forecast scores; the example is not a TimeGrad paper reproduction |
| Probabilistic imputation | `configs/examples/probabilistic_imputation/ETDatasetHour-CSDI.json` | Configured probabilistic imputation scores; the example is not a CSDI paper reproduction |
| Generation | `configs/examples/generation/ETDatasetHour.json` | Configured sample-quality scores |
| Control | `configs/examples/control/ETDatasetHour-Battery.json` | Episode return and configured control scores |

Every completed run has these artifacts:

- `config.json`: resolved component settings, seed, and software versions.
- `manifest.json`: raw-file hashes, channel order, clients, split/scaler data, exclusions, and initialization details.
- `rounds.jsonl` and `clients.jsonl` record pooled/per-client metrics and timing.
  They also record downlink, uplink, and peer bytes per round and per client.
- `summary.json` records completion status, final metrics, and the checkpoint-selection record.
  It also records total time and bytes.
  Its `model` entry gives parameter, memory, and mult-add counts for the global model on one training batch.
  `mult_adds_torchinfo` follows torchinfo; `mult_adds` is half the FLOP count.
- `checkpoints/final.pt` is written when checkpoint saving is enabled.
  Validation-based selection also writes `checkpoints/best_val.pt`.
  Continual runs may add `continual.json`.

Run one config with `python -m kairots --config <path>`.
Inspect its saved directory with `python -m kairots report <runs directory>`.

## Quick test

Run every config for one iteration on the CPU:

```bash
python scripts/smoke.py                  # all tasks
python scripts/smoke.py --task classification
```

## See what you can choose

```bash
python -m kairots list                   # every category and component
python -m kairots list metrics --task Classification
python -m kairots show DLinear            # one component's fields, defaults and allowed values
```

A misspelled name or field gets a suggestion: `--model.name PatchTTS` answers `did you mean PatchTST?`.

## Preview before you train

```bash
python -m kairots --config FILE --dry-run
```

This checks the whole file, overrides included, and prints one line per run without loading data or training.
Runs that already finished are marked with their directory.

The [component catalog](reference/catalog.md) has the same list.
To add your own component, see [Customization](customization/index.md).
