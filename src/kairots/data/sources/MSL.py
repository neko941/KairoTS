"""Load labeled spacecraft telemetry for anomaly detection.

Title: Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding
Authors: Hundman et al.
Venue: ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2018
DOI: none
Preprint: arXiv:1802.04431v3
Code: none
ID: 5252
Family: Data > Source
Tasks: Anomaly detection
Variates: 55
Clients: 1 joined series · 27 entities
Samples: 58,317 train · 73,729 test
Download: Auto

TSLib's arrays join the 27 entities: 58,317 train and 73,729 test steps of 55 channels.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources import _anomaly

CHANNELS = tuple(f"channel_{index:02d}" for index in range(55))

# Entity, train steps, test steps, in the order of the joined arrays.
ENTITIES = (
    ("C-1", 2158, 2264),
    ("C-2", 764, 2051),
    ("D-14", 3675, 2625),
    ("D-15", 2074, 2158),
    ("D-16", 1451, 2191),
    ("F-4", 2244, 3422),
    ("F-5", 2598, 3922),
    ("F-7", 2511, 5054),
    ("F-8", 3342, 2487),
    ("M-1", 2209, 2277),
    ("M-2", 2208, 2277),
    ("M-3", 2037, 2127),
    ("M-4", 2076, 2038),
    ("M-5", 2032, 2303),
    ("M-6", 1565, 2049),
    ("M-7", 1587, 2156),
    ("P-10", 4308, 6100),
    ("P-11", 3969, 3535),
    ("P-14", 2880, 6100),
    ("P-15", 3682, 2856),
    ("S-2", 926, 1827),
    ("T-12", 1145, 2430),
    ("T-13", 1145, 2430),
    ("T-4", 2272, 2217),
    ("T-5", 2272, 2218),
    ("T-8", 748, 1519),
    ("T-9", 439, 1096),
)


@dataclass(kw_only=True)
class MSL(Multivariate):
    GROUP = "Anomaly benchmarks"
    TASKS = ("AnomalyDetection",)
    FILES = {
        "MSL_train.npy": "d767ecfc8ea344f7a6e78f815a84dc79"
        + "23f600df1beb14359f3e73202148b058",
        "MSL_test.npy": "8b479ebeeabb63ff636e8adeb095a7bc"
        + "c46a0cdc7befa189b45b05b1e90c9425",
        "MSL_test_label.npy": "23e120c30a645000f093ff5311de1776"
        + "01b8220ba3ca4281c6376883444f7b97",
    }

    @dataclass(kw_only=True)
    class Config(Multivariate.Config):
        name: str = "MSL"
        raw_path: str = "datasets/MSL/raw"
        # Any subset of the channels, in order (the FITS code uses the first only).
        input_channels: tuple[str, ...] = CHANNELS
        # One client per telemetry entity instead of one joined series.
        entities: bool = False
        # Min-max scale the train and the test part each by its own range (the IncFed
        # MD-RS code). The test range is then read from test data; use with Identity.
        scale_files: bool = False

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return _anomaly.raw(raw_path=config.raw_path, files=cls.FILES)

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return _anomaly.remote(directory="MSL", files=cls.FILES)

    @classmethod
    def load(cls, *, config: Config) -> MSL:
        paths = cls.raw_files(config=config)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"MSL raw files do not exist: {missing}")
        train, test, labels = (np.load(path) for path in paths)
        return cls(
            name=f"{cls.__name__}Entities" if config.entities else cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=_anomaly.entities(
                lengths=ENTITIES
                if config.entities
                else ((cls.__name__, len(train), len(test)),),
                train=train,
                test=test,
                labels=labels,
                channels=CHANNELS,
                selected=config.input_channels,
                scale_files=config.scale_files,
            ),
            manifest_fields={"raw_files": [str(path) for path in paths]},
        )
