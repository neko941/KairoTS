"""Load labeled satellite telemetry for anomaly detection.

Title: Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding
Authors: Hundman et al.
Venue: ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2018
DOI: none
Preprint: arXiv:1802.04431v3
Code: none
ID: 5252
Family: Data > Source
Tasks: Anomaly detection
Variates: 25
Clients: 55 entities
Samples: 135,183 train · 427,617 test
Download: Auto

TSLib's arrays join the 55 entities: 135,183 train and 427,617 test steps of 25 channels.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources import _anomaly

CHANNELS = tuple(f"channel_{index:02d}" for index in range(25))


@dataclass(kw_only=True)
class SMAP(Multivariate):
    GROUP = "Anomaly benchmarks"
    TASKS = ("AnomalyDetection",)
    FILES = {
        "SMAP_train.npy": "1c823bed59f32d45a2e6323ac79bf775"
        + "5c80c2ff68a2d3d7322e4dee40a11010",
        "SMAP_test.npy": "458c3b354b6a602b711241c29fb50518"
        + "dddb0c1c9248d7d2e1691a9c218d4ac0",
        "SMAP_test_label.npy": "55f94fcccc3ae35216cfd6ac5e0e2016"
        + "ad9d08d5ff0aca9f09916c6501380e0f",
    }

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "SMAP"
        raw_path: str = "datasets/SMAP/raw"
        # Any subset of the channels, in order (the FITS code uses the first only).
        input_channels: tuple[str, ...] = CHANNELS

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return _anomaly.raw(raw_path=config.raw_path, files=cls.FILES)

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return _anomaly.remote(directory="SMAP", files=cls.FILES)

    @classmethod
    def load(cls, *, config: Config) -> SMAP:
        paths = cls.raw_files(config=config)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"SMAP raw files do not exist: {missing}")
        train, test, labels = (np.load(path) for path in paths)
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
                    ),
                )
            ],
            manifest_fields={"raw_files": [str(path) for path in paths]},
        )
