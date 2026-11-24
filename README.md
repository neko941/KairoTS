# KairoTS

[![Latest tag](https://img.shields.io/github/v/tag/neko941/KairoTS?sort=semver&label=version)](https://github.com/neko941/KairoTS/tags) [![Tests](https://img.shields.io/github/actions/workflow/status/neko941/KairoTS/tests.yml?branch=main&label=tests)](https://github.com/neko941/KairoTS/actions/workflows/tests.yml) [![Python](https://img.shields.io/badge/python-3.14-blue)](pyproject.toml) [![License: MIT-0](https://img.shields.io/badge/license-MIT--0-green)](LICENSE) [![Stars](https://img.shields.io/github/stars/neko941/KairoTS?style=flat)](https://github.com/neko941/KairoTS/stargazers)

A modular framework for federated time-series learning.
Pick a task, dataset, partition, split, model and strategy by name, and run it on one process or across Ray workers.
Every method follows its paper exactly; where the paper is silent, the official code decides.

**Status:** early development.
The APIs change without notice.

## Install

```bash
pip install -e ".[dev,docs]"
pip install -e ".[analysis]"     # optional: matplotlib for loss landscapes
```

KairoTS needs Python 3.14.
Raw data downloads on first use into `datasets/`.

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

`python -m kairots list` prints the full selectable catalog.

### Tasks

| Category | Task | Description |
|---|---|---|
| Forecasting | [Forecasting](docs/reference/components/tasks/Forecasting.md) | Point forecasts at target positions. |
| Forecasting | [LikelihoodForecasting](docs/reference/components/tasks/LikelihoodForecasting.md) | Gaussian likelihood forecasts at each target position. |
| Forecasting | [ProbabilisticForecasting](docs/reference/components/tasks/ProbabilisticForecasting.md) | Quantile forecasts at each target position. |
| Forecasting | [SampleForecasting](docs/reference/components/tasks/SampleForecasting.md) | Joint forecast trajectories that retain the sample axis. |
| Imputation | [Imputation](docs/reference/components/tasks/Imputation.md) | Reconstruct values hidden from the input window. |
| Imputation | [MaskedImputation](docs/reference/components/tasks/MaskedImputation.md) | Reconstruct values from masked windows and calendar marks. |
| Imputation | [ProbabilisticImputation](docs/reference/components/tasks/ProbabilisticImputation.md) | Conditional imputation with an explicit observation mask. |
| Classification | [Classification](docs/reference/components/tasks/Classification.md) | Assign one label to each input sequence. |
| Detection | [AnomalyDetection](docs/reference/components/tasks/AnomalyDetection.md) | Detect anomalies from reconstruction scores. |
| Generation | [Generation](docs/reference/components/tasks/Generation.md) | Learn and sample unconditional target windows. |
| Control | [Control](docs/reference/components/tasks/Control.md) | Select actions from sequential series windows. |

### Models

| Category | Model | Description |
|---|---|---|
| Linear | [Linear](docs/reference/components/models/Linear.md) | Linear forecasting baseline. |
| Linear | [DLinear](docs/reference/components/models/DLinear.md) | Linear decomposition forecasting. |
| Linear | [NLinear](docs/reference/components/models/NLinear.md) | Normalized linear forecasting. |
| Linear | [Naive](docs/reference/components/models/Naive.md) | Last-value persistence forecast. |
| Recurrent | [GRUD](docs/reference/components/models/GRUD.md) | Missing-aware GRU classifier. |
| Transformer | [Informer](docs/reference/components/models/Informer.md) | ProbSparse attention forecasting. |
| Transformer | [iTransformer](docs/reference/components/models/iTransformer.md) | Inverted attention for multivariate forecasting. |
| Transformer | [iFlashformer](docs/reference/components/models/iFlashformer.md) | FlashAttention iTransformer variant. |
| Transformer | [iFlowformer](docs/reference/components/models/iFlowformer.md) | FlowAttention iTransformer variant. |
| Transformer | [iInformer](docs/reference/components/models/iInformer.md) | ProbSparse iTransformer variant. |
| Transformer | [iReformer](docs/reference/components/models/iReformer.md) | LSH Reformer iTransformer variant. |
| Transformer | [TimesNet](docs/reference/components/models/TimesNet.md) | Period-aware convolutional time-series model. |
| MLP | [TiDE](docs/reference/components/models/TiDE.md) | Dense encoder-decoder for long-term forecasting. |
| KAN | [TimeKAN](docs/reference/components/models/TimeKAN.md) | KAN frequency-decomposition model. |
| Generative | [CSDI](docs/reference/components/models/CSDI.md) | Conditional score-based imputation. |
| Generative | [Denoiser](docs/reference/components/models/Denoiser.md) | DDPM noise predictor for unconditional synthesis. |
| Generative | [TimeGrad](docs/reference/components/models/TimeGrad.md) | Autoregressive diffusion forecasting. |
| Tree | [XGBoost](docs/reference/components/models/XGBoost.md) | Histogram gradient-boosted tree forecasts. |
| Control | [Policy](docs/reference/components/models/Policy.md) | Map each window to action logits. |
| Split | [SplitNN](docs/reference/components/models/SplitNN.md) | Model for vertically partitioned forecasting. |

### Strategies

| Category | Strategy | Description |
|---|---|---|
| Centralized | [Centralized](docs/reference/components/strategies/Centralized.md) | Train one model on pooled client data. |
| Centralized | [LocalOnly](docs/reference/components/strategies/LocalOnly.md) | Train each client alone without aggregation. |
| Federated | [FedAvg](docs/reference/components/strategies/FedAvg.md) | Average participating clients' model updates. |
| Federated | [FedProx](docs/reference/components/strategies/FedProx.md) | FedAvg with a proximal local objective. |
| Federated | [FedPAQ](docs/reference/components/strategies/FedPAQ.md) | Quantize client updates and periodically aggregate. |
| Federated | [FedBABU](docs/reference/components/strategies/FedBABU.md) | Federate the representation while keeping heads local. |
| Federated | [FedPMT](docs/reference/components/strategies/FedPMT.md) | Train selected model layers per client. |
| Federated | [SCAFFOLD](docs/reference/components/strategies/SCAFFOLD.md) | Correct client drift with control variates. |
| Federated | [FedTREND](docs/reference/components/strategies/FedTREND.md) | Use trajectory matching to synthesize training data. |
| Federated | [FedRidge](docs/reference/components/strategies/FedRidge.md) | Fuse client forecasts with one-shot ridge regression. |
| Personalized | [APFL](docs/reference/components/strategies/APFL.md) | Adapt a mixture of local and global models. |
| Personalized | [Ditto](docs/reference/components/strategies/Ditto.md) | Train a personalized model beside the global model. |
| Personalized | [FML](docs/reference/components/strategies/FML.md) | Exchange predictions between global and local models. |
| Personalized | [FLwF2](docs/reference/components/strategies/FLwF2.md) | Use two teachers for federated classification. |
| Personalized | [MoEFL](docs/reference/components/strategies/MoEFL.md) | Specialize federated learning with a mixture of experts. |
| Decentralized | [DFedAvg](docs/reference/components/strategies/DFedAvg.md) | Average peer models over a communication topology. |
| Decentralized | [DFedProx](docs/reference/components/strategies/DFedProx.md) | Combine peer averaging with a proximal objective. |
| Decentralized | [FedA2L](docs/reference/components/strategies/FedA2L.md) | Adapt layer-wise learning rates during decentralized training. |
| Split | [SplitNN](docs/reference/components/strategies/SplitNN.md) | Train vertically partitioned networks across clients. |
| Transfer | [Transfer](docs/reference/components/strategies/Transfer.md) | Fine-tune a source model on target clients. |
| Transfer | [ZeroShot](docs/reference/components/strategies/ZeroShot.md) | Score a pretrained model without local updates. |

`python -m kairots landscape RUN_DIR --dimensions 2` plots a saved run's loss surface (needs the `analysis` extra).

## Checks

```bash
python scripts/format.py         # format, lint and style
python scripts/smoke.py          # every config, one iteration, CPU
python scripts/leakage.py        # training is identical with a poisoned test set
python -m pytest
```

## Documentation

Build it with `python scripts/docs.py` and open `docs/_build/html/index.html`.

- [Getting started](docs/getting-started.md)
- [Customization](docs/customization/index.md): add a model, metric, dataset, ...
- [Architecture](docs/explanation/architecture.md) and [design notes](docs/explanation/notes.md)
- [Contributing](docs/contributing.md)

## Star history

[![Star history](https://api.star-history.com/svg?repos=neko941/KairoTS&type=Date)](https://star-history.com/#neko941/KairoTS&Date)

## License

[MIT-0](LICENSE): anyone may use, copy, modify and distribute it, with no conditions.
Third-party code retains its original licensing terms.

## Support

<a href='https://ko-fi.com/Y1N12B5KZL' target='_blank'><img height='36' style='border:0px;height:36px;' src='https://storage.ko-fi.com/cdn/kofi6.png?v=6' border='0' alt='Buy Me a Coffee at ko-fi.com' /></a>

## Citation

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

Enhanced mixup for improved time series analysis.
*International Journal of Advances in Intelligent Informatics*, 11(2), 227 (2025).
[doi:10.26555/ijain.v11i2.1592](https://doi.org/10.26555/ijain.v11i2.1592).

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
