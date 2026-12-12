# KairoTS

[![Latest tag](https://img.shields.io/github/v/tag/neko941/KairoTS?sort=semver&label=version&color=blue)](https://github.com/neko941/KairoTS/tags) [![Tests](https://img.shields.io/github/actions/workflow/status/neko941/KairoTS/tests.yml?branch=main&label=tests)](https://github.com/neko941/KairoTS/actions/workflows/tests.yml) [![Python](https://img.shields.io/badge/python-3.14-blue)](pyproject.toml) [![License: MIT-0](https://img.shields.io/badge/license-MIT--0-green)](LICENSE) [![Stars](https://img.shields.io/github/stars/neko941/KairoTS?style=flat)](https://github.com/neko941/KairoTS/stargazers)

KairoTS (pronounced /ˈkaɪrɒs/ or /ˈkaɪrəs/) is a modular framework for federated time-series learning.
Pick a task, dataset, partition, split, model and strategy by name, and run it on one process or across Ray workers.
Every method follows its paper exactly; where the paper is silent, the official code decides.

**Status:** early development.
The APIs change without notice.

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

## Quickstart

```bash
# Reproduce one published table cell: DLinear, ETTh1, horizon 96
python -m kairots --config configs/reproduce/DLinear/Table2-ETTh1.json --run DLinear-96

# Federated demos
python -m kairots --config configs/examples/forecasting/ETDatasetHour.json
python -m kairots --config configs/examples/classification/BasicMotions.json --strategy.iterations 5

python -m kairots list           # every selectable component
python -m kairots report runs    # summary table of completed runs
```

Any config field can be overridden as `--namespace.field value`.
Each run writes a self-contained directory under `runs/`.
An interrupted run continues with the same config plus `--runtime.resume <run directory>`.

## Configs

Configs are organized by paper, one file per table and dataset (and model, when a table's models differ in settings).
A file holds the shared settings once and sweeps only what changes (horizon, fold, ...) and seeds.

```text
configs/
  <author><year>-<method>/Table<N>[-<Model>][-<Dataset>].json   one table on one dataset
  examples/<task>/<name>.json                     feature demos and settings no paper reports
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
Known differences from each paper are recorded in the [design notes](docs/explanation/notes.md).

## Coverage

Each category links to its page in the [documentation](https://neko941.github.io/KairoTS/), which lists every component by group.
`python -m kairots list` prints the same catalog.

<!-- catalog:start -->

| Category | Count | Families |
|---|---|---|
| [`adaptation`](https://neko941.github.io/KairoTS/reference/components/adaptation/index.html) | 1 |  |
| [`augmentations`](https://neko941.github.io/KairoTS/reference/components/augmentations/index.html) | 14 |  |
| [`data/combined`](https://neko941.github.io/KairoTS/reference/components/data/combined/index.html) | 4 |  |
| [`data/partitions`](https://neko941.github.io/KairoTS/reference/components/data/partitions/index.html) | 8 |  |
| [`data/sources`](https://neko941.github.io/KairoTS/reference/components/data/sources/index.html) | 28 | Weather and air, Anomaly benchmarks, Competitions, Energy, Health, Finance, Traffic, Classification archives |
| [`data/splits`](https://neko941.github.io/KairoTS/reference/components/data/splits/index.html) | 8 |  |
| [`data/stores`](https://neko941.github.io/KairoTS/reference/components/data/stores/index.html) | 1 |  |
| [`data/views`](https://neko941.github.io/KairoTS/reference/components/data/views/index.html) | 3 |  |
| [`environments`](https://neko941.github.io/KairoTS/reference/components/environments/index.html) | 1 |  |
| [`evaluation`](https://neko941.github.io/KairoTS/reference/components/evaluation/index.html) | 10 |  |
| [`initializers`](https://neko941.github.io/KairoTS/reference/components/initializers/index.html) | 4 |  |
| [`learners`](https://neko941.github.io/KairoTS/reference/components/learners/index.html) | 5 |  |
| [`metrics`](https://neko941.github.io/KairoTS/reference/components/metrics/index.html) | 47 |  |
| [`models`](https://neko941.github.io/KairoTS/reference/components/models/index.html) | 48 | Transformer, Recurrent, Linear, Convolutional, MLP, Generative, Control, Graph, KAN, Latent, Spiking, Split, StateSpace, Tree |
| [`optimizers`](https://neko941.github.io/KairoTS/reference/components/optimizers/index.html) | 3 |  |
| [`replay`](https://neko941.github.io/KairoTS/reference/components/replay/index.html) | 1 |  |
| [`runtime/executors`](https://neko941.github.io/KairoTS/reference/components/runtime/executors/index.html) | 2 |  |
| [`scalers`](https://neko941.github.io/KairoTS/reference/components/scalers/index.html) | 3 |  |
| [`schedulers`](https://neko941.github.io/KairoTS/reference/components/schedulers/index.html) | 7 |  |
| [`strategies`](https://neko941.github.io/KairoTS/reference/components/strategies/index.html) | 30 | Decentralized, FakeQuantized, Heterogeneous, Masked, NonFederated, PartialTraining, Personalized, Proximal, Quantized, RealQuantized, Sliced, Traditional |
| [`tasks`](https://neko941.github.io/KairoTS/reference/components/tasks/index.html) | 12 | Forecasting, Imputation, Classification, Control, Detection, Generation |
| [`topologies`](https://neko941.github.io/KairoTS/reference/components/topologies/index.html) | 2 |  |
| [`training`](https://neko941.github.io/KairoTS/reference/components/training/index.html) | 4 |  |

<!-- catalog:end -->

`python -m kairots landscape RUN_DIR --dimensions 2` plots a saved run's loss surface (needs the `analysis` extra).

## Checks

```bash
python scripts/format.py         # format, lint and style
python scripts/smoke.py          # every config, one iteration, CPU
python scripts/leakage.py        # training is identical with a poisoned test set
python -m pytest
```

## Documentation

The documentation is hosted at <https://neko941.github.io/KairoTS/>.
Build it locally with `python scripts/docs.py` and open `docs/_build/html/index.html`.

- [Getting started](docs/getting-started.md)
- [Customization](docs/customization/index.md): add a model, metric, dataset, ...
- [Architecture](docs/explanation/architecture.md) and [design notes](docs/explanation/notes.md)
- [Contributing](docs/contributing.md)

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
    version = {0.4.0},
    url = {https://github.com/neko941/KairoTS},
}
```

### FedProC

[![SoftwareX 2026](https://img.shields.io/badge/SoftwareX_2026-purple)](https://doi.org/10.1016/j.softx.2026.102646) [![FedProC GitHub stars](https://img.shields.io/github/stars/nclabteam/FedProC?style=flat)](https://github.com/nclabteam/FedProC)

<details>
<summary>FedProC BibTeX</summary>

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
<summary>FedA2L BibTeX</summary>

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
<summary>TS-EMixup BibTeX</summary>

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
