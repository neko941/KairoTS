# Datasets

A dataset is a **source**.
Sources form a hierarchy by structure kind, then family, then variant; only concrete variants are selectable.

**Copy:** `src/kairots/data/sources/ETDataset.py` (variant: `ETTh1`)

```text
Source (base.py)
  Multivariate          aligned channels on one regular time grid (series)
      ETDataset           variants: ETTh1, ETTh2, ETTm1, ETTm2, hourly
                           hourly combines ETTh1 + ETTh2 (one client each)
    JenaWeather         single file: one station, 21 channels, 10-minute steps
    BeijingAirQuality   UCI 501: 12 stations as clients, 11 hourly channels, NaN where missing
    Weather5K           WEATHER-5K station files unzipped by hand, one client each
    TinyWeather5K       a fixed 200 of those stations, read from the full set
    Electricity         TSLib's ECL: 321 households as channels, hourly
    SolarEnergy         LSTNet's Solar-Energy: 137 PV plants as channels, 10-minute
    Hierarchical        every series of a hierarchy as channels, with its summing matrix
      TourismLarge      555 monthly Australian tourism series, 304 at the bottom level
  Collection            differently sized univariate series, one client each
    M1                    Monash `.tsf`; `variant`: Yearly, Quarterly, Monthly
    M3                    original competition `.xls`; `variant`: Yearly, Quarterly, Monthly, Other
    M4                    official train/test folds; `variant`: Yearly, Quarterly, Monthly, Weekly, Daily, Hourly
    NN5                   Monash `.tsf`, 111 daily cash-machine series; `variant`: Daily, DailyMissing
    CIF2016               Monash `.tsf`, 72 monthly series; `variant`: Monthly12, Monthly6 (by horizon)
    Wikipedia             Monash `.tsf`, 145,063 daily page-view series; `variant`: Daily
    M5                   official grouped retail-sales folds and weights
      M5                 30,490 product-store series, 28-day holdout via `fold`
  Panel                 many equal-length labeled sequences (classification)
    UEA                 variant: BasicMotions or EthanolConcentration; shared `.ts` reader
    CHBMIT              scalp EEG seizure detection, one client per case; `per_channel` makes each channel window its own sample
    HARTH               free-living activity, 22 subjects, back and thigh accelerometers; one client per subject
    HAR70Plus           free-living activity of 18 adults aged 70-95; one client per subject
    UCIHAR              30 subjects' smartphone activity, official 70/30 subject folds; one client per subject
    Irregular           rows are a sample's own observation times, NaN where unobserved
      PhysioNet2012     protocol: mortality or CSDI imputation
  SpatioTemporal        sensor networks recorded over time
    PeMS                variant: PEMS03 (358 sensors, flow), PEMS04 (307, three channels), PEMS07 (883, flow), PEMS08 (170, three channels); one network frame
```

A series source returns frames with `date` and the channels.
A panel source returns one row per sample and step: `sample, step, fold, label` and the channels.
The HAR sources share `_har.py`: windows that cross an activity boundary are dropped, and samples stay in recording order.
`test_subjects` and `validation_subjects` hold whole subjects out; `ClassTimeRatio` cuts each subject's activities by time instead.

## Combine datasets

`data.source.combine` rearranges the chosen dataset or joins others to it; it is off unless set.

| Name | Result |
|---|---|
| `RowConcat` | each channel of each client as its own univariate client |
| `ColumnConcat` | all clients as channels of one client, joined on date; list the joined names in `input_channels` |
| `NodeConcat` | every node of a sensor network as a channel of one client |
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

M5 stores the 30,490 bottom-level product-store series as one multivariate client.
Its generated `series_00000`-style channel names retain the original product and store identifiers.
Those identifiers remain in the source manifest.
`M5WRMSSE` aggregates bottom-level predictions through the official 12-level hierarchy.
It uses the corresponding released fold weights.
Set `fold` to `validation` or `evaluation` to select the corresponding official 28-day actuals and weight files.
The `M5/TableB-Naive.json` config checks the final-fold data and one-step persistence baseline.
It checks the WRMSSE metric against the paper's reported Naive result.
The check is reproducible.
