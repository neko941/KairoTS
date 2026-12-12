"""Load water-treatment telemetry and attack labels.

Title: A Dataset to Support Research in the Design of Secure Water Treatment Systems
Authors: Goh et al.
Venue: International Conference on Critical Information Infrastructures Security, 2016
DOI: 10.1007/978-3-319-71368-7_8
Preprint: none
Code: none
ID: 4036636
Family: Data > Source
Tasks: Anomaly detection
Variates: 51
Download: Auto
Data note: Normal-operation train, attack-labelled test.

TSLib's `swat_train2.csv` (normal operation) trains and `swat2.csv` (with attacks) tests, with 51 sensor and actuator channels.
The last column is the label (1 = attack).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources import _anomaly

CHANNELS = (
    *"FIT101 LIT101 MV101 P101 P102 AIT201 AIT202 AIT203 FIT201 MV201".split(),
    *"P201 P202 P203 P204 P205 P206 DPIT301 FIT301 LIT301 MV301 MV302".split(),
    *"MV303 MV304 P301 P302 AIT401 AIT402 FIT401 LIT401 P401 P402 P403".split(),
    *"P404 UV401 AIT501 AIT502 AIT503 AIT504 FIT501 FIT502 FIT503 FIT504".split(),
    *"P501 P502 PIT501 PIT502 PIT503 FIT601 P601 P602 P603".split(),
)


@dataclass(kw_only=True)
class SWaT(Multivariate):
    GROUP = "Anomaly benchmarks"
    TASKS = ("AnomalyDetection",)
    FILES = {
        "swat_train2.csv": "cfdba4611fd7b093246309eae7b249da"
        + "05decff8cde640c8283bfef8e6eaf5fb",
        "swat2.csv": "23c5bacf78de7527aac031ad43acc7ac"
        + "99ec49b17b645aaa2a74a4a7d60a0a80",
    }

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "SWaT"
        raw_path: str = "datasets/SWaT/raw"
        # Any subset of the channels, in order.
        input_channels: tuple[str, ...] = CHANNELS

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return _anomaly.raw(raw_path=config.raw_path, files=cls.FILES)

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return _anomaly.remote(directory="SWaT", files=cls.FILES)

    @classmethod
    def load(cls, *, config: Config) -> SWaT:
        paths = cls.raw_files(config=config)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"SWaT raw files do not exist: {missing}")
        # Header names carry stray spaces, so columns are taken by position.
        train, test = (pl.read_csv(path).to_numpy() for path in paths)
        labels = test[:, -1].astype(np.int32)
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=[
                (
                    cls.__name__,
                    _anomaly.frame(
                        train=train[:, :-1],
                        test=test[:, :-1],
                        labels=labels,
                        channels=CHANNELS,
                        selected=config.input_channels,
                    ),
                )
            ],
            manifest_fields={"raw_files": [str(path) for path in paths]},
        )
