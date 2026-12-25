# <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/kairots-mark-light.svg"><img src="docs/assets/kairots-mark-dark.svg" alt="" height="30"></picture> KairoTS

[![Latest tag](https://img.shields.io/github/v/tag/neko941/KairoTS?sort=semver&label=version&color=blue)](https://github.com/neko941/KairoTS/tags) [![Tests](https://img.shields.io/github/actions/workflow/status/neko941/KairoTS/tests.yml?branch=main&label=tests)](https://github.com/neko941/KairoTS/actions/workflows/tests.yml) [![Python](https://img.shields.io/badge/python-3.14-blue)](pyproject.toml) [![License: MIT-0](https://img.shields.io/badge/license-MIT--0-green)](LICENSE) [![Stars](https://img.shields.io/github/stars/neko941/KairoTS?style=flat)](https://github.com/neko941/KairoTS/stargazers)
[![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia&logoColor=white)](#platform-support) [![Apple Silicon MPS](https://img.shields.io/badge/Apple%20Silicon-MPS-000000?logo=apple&logoColor=white)](#platform-support) [![Linux | Windows | macOS](https://img.shields.io/badge/OS-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey)](#platform-support) [![Conda](https://img.shields.io/badge/conda-supported-44A833?logo=conda-forge&logoColor=white)](#install)

**One framework for time-series learning: centralized, federated, continual, online or at test time.**
Pick a dataset, a task, a model and a way of learning by name, then run it on your laptop or across Ray workers.

```bash
git clone https://github.com/neko941/KairoTS && cd KairoTS
pip install -e .
python -m kairots --config configs/examples/forecasting/ETDatasetHour.json --strategy.name Centralized
```

That trains one model on all the data.
Change `Centralized` to `LocalOnly` for one model per client, or to `FedAvg` for federated learning: nothing else changes.

## Why KairoTS

- **More than forecasting.** Imputation, classification, anomaly detection, generation and control use the same config and runner.
- **Centralized or federated, same code.** Train on pooled data, per client, or federated: averaged, personalized, decentralized, split or compressed.
- **Models that keep learning.** Continual training, online updates and test-time adaptation are settings, not separate projects.
- **Faithful to the papers.** Methods follow the paper, then the official code where the paper is silent; each docstring records known differences.
- **Published tables, ready to run.** Reproduction configs name the paper, the table and the code commit they follow.
- **Tested for leakage.** A check poisons the test set and requires training to stay bitwise identical.
- **Communication is counted.** Every run reports the bytes clients send and receive, including compressed updates.
- **Easy to extend.** One class in your own file becomes selectable by name, with no fork.

## What you can combine

Pick one from each row, by name.
A combination that cannot work is rejected before any data is prepared.

| Choose | From these families |
|---|---|
| **Data** | Weather and air, Energy, Traffic, Health, Finance, Competitions, Anomaly benchmarks, Classification archives, Radio |
| **Task** | Forecasting, Imputation, Classification, Detection, Generation, Control |
| **Model** | Linear, MLP, KAN, Tree, Statistical, Recurrent, Convolutional, Graph, Transformer, StateSpace, Spiking, Generative, Latent, Clustering, Split, Control |
| **Training** | Offline, Continual, Online |
| **Strategy** | Centralized, Federated, Personalized, Decentralized, Split, Transfer |
| **Evaluation** | Frozen, Generation, Online learning, Test-time adaptation, Prediction intervals, Anomaly thresholds, Anomaly ranking |

The [catalogue](https://neko941.github.io/KairoTS/catalogue/) lists the methods in each family, with charts, filters and paper links.
`python -m kairots list models` prints one category in the terminal, and [your own](#your-own-models-and-strategies) join by the same name lookup.

## More to run

```bash
# Reproduce one published table cell: DLinear, ETTh1, horizon 96
python -m kairots --config configs/reproduce/DLinear/Table2-ETTh1.json --run DLinear-96

# Federated demos
python -m kairots --config configs/examples/forecasting/ETDatasetHour.json
python -m kairots --config configs/examples/classification/BasicMotions.json --strategy.iterations 5

python -m kairots list                            # every selectable component
python -m kairots list models --task Forecasting  # one category, for one task
python -m kairots show DLinear                    # its settings, defaults and limits
python -m kairots report runs    # summary table of completed runs
```

Any config field can be overridden as `--namespace.field value`.
Each run writes a self-contained directory under `runs/`.
An interrupted run continues with the same config plus `--runtime.resume <run directory>`.
`python -m kairots landscape RUN_DIR --dimensions 2` plots a saved run's loss surface (needs the `analysis` extra).

## Your own models and strategies

Write a component in your own file, register it, and select it by name like a built-in one.

```python
import kairots
from kairots.strategies.FedAvg import FedAvg


@kairots.register(category="strategies")
class FedMedian(FedAvg):
    ...  # aggregate with a median instead of a mean


if __name__ == "__main__":
    kairots.main()  # python my_method.py --config my_config.json --strategy.name FedMedian
```

[Outside KairoTS](docs/customization/outside.md) covers one file, two files and a package of your own, and `examples/` has runnable versions.

## Install

As a library, to use or extend it from your own project:

```bash
pip install git+https://github.com/neko941/KairoTS
```

To work on KairoTS itself, from a clone:

```bash
pip install -e ".[dev,docs]" --group tools
pip install -e ".[analysis]"     # optional: matplotlib for loss landscapes
pip install -e ".[triton,cuda]"  # optional: GPU Triton and CUDA JIT kernels
```

KairoTS needs Python 3.14.
Raw data downloads on first use into `datasets/`.

With conda (recommended; same commands on Linux, Windows and macOS):

```bash
git clone https://github.com/neko941/KairoTS && cd KairoTS
conda create -p .conda python=3.14 pip
conda activate ./.conda
pip install -e .
```

Conda provides Python 3.14.
Dependencies come from `pyproject.toml` via pip.
macOS gets the Apple Silicon (MPS) PyTorch wheel.
Linux and Windows get the CUDA wheel where available.

KairoTS is pronounced /ˈkaɪrɒs/ or /ˈkaɪrəs/.

**Status:** early development.
The APIs change without notice.

## Configs

Configs are organized by paper, one file per table and dataset (and model, when a table's models differ in settings).
A file holds the shared settings once and sweeps only what changes (horizon, fold, ...) and seeds.

```text
configs/
  reproduce/<paper>/Table<N>[-<Model>][-<Dataset>].json   one table on one dataset
  examples/<task>/<name>.json                            feature demos and settings no paper reports
```

```json
{
  "reproduces": {"paper": "arXiv:2205.13504v3", "code": "https://github.com/cure-lab/LTSF-Linear/tree/0c113668"},
  "seeds": [941, 942, 943],
  "task": {"name": "Forecasting"}, "data": {"...": "..."}, "model": {"name": "DLinear"},
  "sweep": {
    "data.split.output_length": [96, 192, 336, 720],
    "data.source.batch_size": [8, 8, 32, 32]
  }
}
```

`sweep` maps dotted fields to equal-length lists, just like command-line overrides.
The lists are zipped, so run i takes every field's i-th value.
Each run is named by the first field's value.
A list of such maps runs their product.
Its name joins the parts with `-`.
For example, `"sweep": [{"model.name": ["Linear", "DLinear"]}, {...}]` gives `DLinear-96`.
`--config FILE` runs every sweep entry and seed; `--run 96` and `--seed 941` select one of each.

The documentation's "Paper settings covered" page is generated from the config metadata.
Known differences from each paper are in the docstring of the component.

## Platform support

| Backend | Hardware | Operating systems |
|---|---|---|
| CUDA | NVIDIA GPUs | Linux, Windows |
| MPS (Metal) | Apple Silicon Macs (M-series) | macOS |
| CPU | any 64-bit x86 or ARM processor | Linux, Windows, macOS |

`runtime.device` defaults to `auto`.
Auto resolves **CUDA > MPS > CPU** in one place.
Force it per run with `--runtime.device cpu|cuda|mps`.
Ray workers select MPS in-process.
`runtime.num_gpus` stays `0` on macOS because Ray has no MPS resource.

MPS has no float64.
Modules and batches moved to MPS are cast to float32.
Float64 metrics are scored on CPU.
Use `cpu` for exact float64 analytic strategies.
Deterministic algorithms are warn-only on MPS.
The `vllm` extra is Linux-only.
The `triton` and `cuda` extras do not install on macOS.

## Checks

```bash
python scripts/format.py         # format, lint and style
python scripts/smoke.py          # every config, one iteration, CPU
python scripts/leakage.py        # training is identical with a poisoned test set
python -m pytest
```

## Documentation

Read it at <https://neko941.github.io/KairoTS/>.

| I want to | Read |
|---|---|
| run my first experiment | [Getting started](docs/getting-started.md) |
| see everything KairoTS supports, in charts | [What KairoTS supports](https://neko941.github.io/KairoTS/reference/support.html) |
| find a method, dataset or metric by name | [All components](https://neko941.github.io/KairoTS/reference/catalog.html) |
| reproduce a paper's table | [Paper settings covered](https://neko941.github.io/KairoTS/reference/reproductions.html) |
| choose or prepare data | [Datasets](docs/customization/datasets.md), [partitions](docs/customization/partitions.md), [splits](docs/customization/splits.md) |
| choose how clients learn together | [Strategies](docs/customization/strategies.md) |
| train continually, online or at test time | [Training](docs/customization/training.md), [evaluation](docs/customization/evaluation.md) |
| add my own component | [Customization](docs/customization/index.md) |
| understand the code | [Architecture](docs/explanation/architecture.md) |
| contribute | [Contributing](docs/contributing.md) |

To build it locally, run `python scripts/docs.py` and open `docs/_build/html/index.html`.

## Star history

[![Star history](https://api.star-history.com/svg?repos=neko941/KairoTS&type=Date)](https://star-history.com/#neko941/KairoTS&Date)

## Support

<a href='https://ko-fi.com/Y1N12B5KZL' target='_blank'><img height='36' style='border:0px;height:36px;' src='https://storage.ko-fi.com/cdn/kofi6.png?v=6' border='0' alt='Buy Me a Coffee at ko-fi.com' /></a>

## Citation

### KairoTS

```bibtex
@software{Nguyen_KairoTS_2026,
    title = {KairoTS: A modular federated time-series learning framework},
    author = {Khoa Nguyen},
    year = {2026},
    url = {https://github.com/neko941/KairoTS},
}
```

### FedProC

[![SoftwareX 2026](https://img.shields.io/badge/SoftwareX_2026-purple)](https://doi.org/10.1016/j.softx.2026.102646) [![FedProC GitHub stars](https://img.shields.io/github/stars/nclabteam/FedProC?style=flat)](https://github.com/nclabteam/FedProC)

<details>
<summary></summary>

```bibtex
@article{NGUYEN2026102646,
    title = {FedProC: A Benchmarking Framework for Federated Time-Series Forecasting},
    journal = {SoftwareX},
    volume = {34},
    pages = {102646},
    year = {2026},
    issn = {2352-7110},
    doi = {https://doi.org/10.1016/j.softx.2026.102646},
    author = {Khoa Nguyen and Taehong Kim},
}
```
</details>

### FedA2L

[![FGCS 2027](https://img.shields.io/badge/FGCS_2027-purple)](https://doi.org/10.1016/j.future.2026.108743) [![arXiv 2608.09208](https://img.shields.io/badge/arXiv-2608.09208-b31b1b)](https://arxiv.org/abs/2608.09208) [![FedA2L GitHub stars](https://img.shields.io/github/stars/nclabteam/FedA2L?style=flat)](https://github.com/nclabteam/FedA2L)

<details>
<summary></summary>

```bibtex
@article{VO2027108743,
    title = {FedA2L: Adaptive layer-wise learning rate adjustment in decentralized federated learning},
    journal = {Future Generation Computer Systems},
    volume = {186},
    pages = {108743},
    year = {2027},
    issn = {0167-739X},
    doi = {https://doi.org/10.1016/j.future.2026.108743},
    url = {https://www.sciencedirect.com/science/article/pii/S0167739X26003778},
    author = {Van Truong Vo and Khoa Nguyen and Taehong Kim},
}
```
</details>

### TS-EMixup

[![IJAIN 2025](https://img.shields.io/badge/IJAIN_2025-purple)](https://doi.org/10.26555/ijain.v11i2.1592)

<details>
<summary></summary>

```bibtex
@article{Nguyen_2025,
    title = {Enhanced mixup for improved time series analysis},
    volume = {11},
    ISSN = {2442-6571},
    url = {http://dx.doi.org/10.26555/ijain.v11i2.1592},
    DOI = {10.26555/ijain.v11i2.1592},
    number = {2},
    journal = {International Journal of Advances in Intelligent Informatics},
    publisher = {Universitas Ahmad Dahlan},
    author = {Nguyen, Khoa Tho Anh and Nguyen, Khoa and Kim, Taehong and Tran, Ngoc Hong and Dinh, Vinh},
    year = {2025},
    month = May,
    pages = {227}
}
```
</details>
