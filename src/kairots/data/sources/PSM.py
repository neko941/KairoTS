"""Load server metrics with per-step anomaly labels.

Title: Practical Approach to Asynchronous Multivariate Time Series Anomaly Detection and Localization
Authors: Abdulaal et al.
Venue: ACM SIGKDD Conference on Knowledge Discovery and Data Mining, 2021
DOI: 10.1145/3447548.3467174
Preprint: none
Code: none
ID: 5110
Family: Data > Source
Tasks: Anomaly detection
Variates: 25
Samples: 132,481 train · 87,841 test
Download: Auto
Data note: Missing values become 0.

eBay server-node metrics: 132,481 train and 87,841 test steps of 25 channels; missing values become 0.
TSLib's copies are byte-identical and serve as the fallback download.
"""

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources import _anomaly

CHANNELS = tuple(f"feature_{index}" for index in range(25))
ORIGINAL = "https://raw.githubusercontent.com/eBay/RANSynCoders/948e61eb579815ff2a6bce721332d8220d59ca47/data"


@dataclass(kw_only=True)
class PSM(Multivariate):
    GROUP = "Anomaly benchmarks"
    TASKS = ("AnomalyDetection",)
    FILES = {
        "train.csv": "816e0e2a5356b3b09d356925cd9a0fe1"
        + "d327e3b350e9336d26ee3e650c72e112",
        "test.csv": "566bc50117d13f58793d830c14975c55"
        + "f627cab63953265d7d6ce2dbcf2b0f80",
        "test_label.csv": "e5b6b0c716a9b3d52e3a1b0676152781"
        + "1f75a218790c37b8a5e806741aeb0676",
    }

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "PSM"
        raw_path: str = "datasets/PSM/raw"
        # Any subset of the channels, in order.
        input_channels: tuple[str, ...] = CHANNELS
        # Min-max scale the train and the test part each by its own range (the IncFed
        # MD-RS code). The test range is then read from test data; use with Identity.
        scale_files: bool = False

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return _anomaly.raw(raw_path=config.raw_path, files=cls.FILES)

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return _anomaly.remote(directory="PSM", files=cls.FILES, original=ORIGINAL)

    @classmethod
    def load(cls, *, config: Config) -> PSM:
        paths = cls.raw_files(config=config)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"PSM raw files do not exist: {missing}")
        train, test = (
            pl.read_csv(path).select(CHANNELS).to_numpy() for path in paths[:2]
        )
        labels = pl.read_csv(paths[2]).get_column("label").to_numpy()
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=[
                (
                    cls.__name__,
                    _anomaly.frame(
                        train=train,
                        test=test,
                        labels=labels,
                        channels=CHANNELS,
                        selected=config.input_channels,
                        scale_files=config.scale_files,
                    ),
                )
            ],
            manifest_fields={"raw_files": [str(path) for path in paths]},
        )
