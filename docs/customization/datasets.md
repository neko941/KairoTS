# Datasets

A dataset is a **source**.
Its structure kind decides which partitions and splits fit it.

**Copy:** `src/kairots/data/sources/ETDataset.py` (variant: `ETTh1`)

## From raw files to a batch

Boxes are directories under `src/kairots/`, in the order they apply.

```mermaid
flowchart TD
    subgraph prepare["Prepared once and cached"]
        kinds["data/kinds: the shape of the data"] -.->|inherited by| sources
        sources["data/sources: read the raw files"] --> combined["data/combined: rearrange or join datasets (optional)"]
        combined --> partitions["data/partitions: which rows belong to which client"]
        partitions --> splits["data/splits: train, validation and test windows"]
        splits --> scalers["scalers: fit on each client's train rows"]
        scalers --> stores["data/stores: write the client files"]
    end
    subgraph run["Every batch"]
        views["data/views: gather windows into batches"] --> augmentations["augmentations: change training inputs (optional)"]
        augmentations --> tasks["tasks: model input and target"]
    end
    stores --> views
```

Changing a setting in the upper box prepares a new copy; earlier copies are kept.
Changing the view or the augmentation reuses the prepared copy.

| Setting under `data` | Directory | Options |
|---|---|---|
| `source` | `data/sources` | [Kinds of dataset](#kinds-of-dataset) |
| `source.combine` | `data/combined` | [Combine datasets](#combine-datasets) |
| `partition` | `data/partitions` | [Partitions](partitions.md) |
| `split` | `data/splits` | [Splits](splits.md) |
| `scaler` | `scalers` | [Scalers](scalers.md) |
| `store` | `data/stores` | `Parquet` |
| `view` | `data/views` | `Offline`: shuffled training batches; `Ordered`: time order, for streams; `InstanceNormalized`: normalizes each panel sample by itself |
| `augmentation` | `augmentations` | [Augmentations](augmentations.md) |

## Kinds of dataset

Boxes are structure kinds; arrows are inheritance.

```mermaid
flowchart LR
    Source --> Multivariate["Multivariate: aligned channels on one time grid"]
    Source --> Collection["Collection: many series of different lengths"]
    Source --> Panel["Panel: many labeled sequences"]
    Source --> SpatioTemporal["SpatioTemporal: a sensor network over time"]
    Multivariate --> Hierarchical["Hierarchical: series that add up along a hierarchy"]
    Panel --> Irregular["Irregular: each sample has its own observation times"]
```

| Kind | One client is | Examples |
|---|---|---|
| `Multivariate` | one file: a site, station or machine | `ETDataset`, `Electricity`, `JenaWeather`, `SMD` |
| `Hierarchical` | the whole hierarchy, one channel per series | `TourismLarge` |
| `Collection` | one univariate series | `M1`, `M3`, `M4`, `NN5`, `Wikipedia` |
| `Panel` | one subject or case, or a share of the samples | `UEA`, `HARTH`, `UCIHAR`, `CHBMIT` |
| `Irregular` | one group of patients | `PhysioNet2012` |
| `SpatioTemporal` | one sensor, or the whole network with `NodeConcat` | `PeMS` |

The [component catalog](../reference/catalog.md) lists every dataset by field, and each dataset's page has its size, sampling rate, variants and options.

A series source returns frames with `date` and the channels.
A panel source returns one row per sample and step: `sample, step, fold, label` and the channels.
The HAR sources share `_har.py`: windows that cross an activity boundary are dropped, and samples stay in recording order.
`test_subjects` and `validation_subjects` hold whole subjects out; `ClassTimeRatio` cuts each subject's activities by time instead.

## Combine datasets

`data.source.combine` rearranges the chosen dataset or joins others to it; it is off unless set.

```mermaid
flowchart LR
    channels["clients × channels"] -->|split channels| rows["one client per channel"]
    channels -->|join clients| columns["one client with every channel"]
    network["a sensor network"] -->|join nodes| nodes["one client, one channel per node"]
    several["several datasets"] -->|join on date| joined["one client with every feature"]
```

| Name | Result |
|---|---|
| `RowConcat` | each channel of each client as its own univariate client |
| `ColumnConcat` | all clients as channels of one client, joined on date; list the joined names in `input_channels` |
| `NodeConcat` | every node of a sensor network as a channel of one client, or one of several equal `part`s of the network |
| `FeatureJoin` | `data.source` and the datasets in `join_with`, joined on exact dates as one client |

```json
"source": {"name": "Electricity", "raw_path": "datasets/Electricity/raw", "combine": "RowConcat"}
```

Use an object to set options:

```json
"combine": {"name": "RowConcat", "channels": ["0", "1"]}
```

A new combination is one file in `src/kairots/data/combined/` that subclasses `Combine` and defines `channels` and `apply`.

## Contract

| Member | Purpose |
|---|---|
| `Config` | subclass the family's `Config`; `raw_path`, `input_channels`, `batch_size`; panel sources add `input_length`, `num_classes` |
| `remote_files(*, config) -> tuple[RemoteFile, ...]` | where to download the raw files (mirrors, sha256) |
| `raw_files(*, config) -> list[Path]` | files read, known without reading them (cache key) |
| `load(*, config) -> Source` | read raw files; return clients as `(name, frame)` |

A new dataset variant can be a config field when its reader and schema are shared.
ETDataset uses `variant` for ETTh1, ETTh2, ETTm1, ETTm2 or the hourly ETTh1 + ETTh2 composite.
M1, M3 and M4 use `variant` for their frequency; the defaults are `Yearly`.
M4 `categories` adds six one-hot domain channels (Demographic, Finance, Industry, Macro, Micro, Other) from the M4 info file; ES-RNN reads them.
NN5, CIF2016 and Wikipedia read the Monash archive's `.tsf` files (shared reader `_tsf.py`); each series' last forecast horizon is its test fold.
UEA selects a problem with `variant`, and PeMS selects its district with `variant`.
PhysioNet2012 uses `protocol` to choose mortality classification or CSDI imputation.
Raw files are read-only.
The Parquet store prepares them once under `datasets/`.
It rebuilds only when a raw file or the config changes.

## Select it

```json
"data": {"source": {"name": "ETDataset", "variant": "ETTh1", "raw_path": "datasets/ETDataset/raw"}}
```

Run `python -m kairots prepare --config <file>` to build the store without training.
