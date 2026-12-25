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
Clients: 1 joined series · 53 entities
Samples: 135,183 train · 427,617 test
Download: Auto

TSLib's arrays join 53 of the 55 labeled entities, all but P-2, which the label file lists twice.
They hold 135,183 train and 427,617 test steps of 25 channels.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Multivariate import Multivariate
from kairots.data.sources import _anomaly

CHANNELS = tuple(f"channel_{index:02d}" for index in range(25))

# Entity, train steps, test steps, in the order of the joined arrays.
ENTITIES = (
    ("A-1", 2880, 8640),
    ("A-2", 2648, 7914),
    ("A-3", 2736, 8205),
    ("A-4", 2690, 8080),
    ("A-5", 705, 4693),
    ("A-6", 682, 4453),
    ("A-7", 2879, 8631),
    ("A-8", 762, 8375),
    ("A-9", 762, 8434),
    ("B-1", 2435, 8044),
    ("D-1", 2849, 8509),
    ("D-11", 2611, 7431),
    ("D-12", 312, 7918),
    ("D-13", 1490, 7663),
    ("D-2", 2880, 8595),
    ("D-3", 2880, 8640),
    ("D-4", 2833, 8473),
    ("D-5", 2561, 7628),
    ("D-6", 2594, 7884),
    ("D-7", 2583, 7642),
    ("D-8", 2602, 7874),
    ("D-9", 2583, 7406),
    ("E-1", 2880, 8516),
    ("E-10", 2880, 8505),
    ("E-11", 2880, 8514),
    ("E-12", 2880, 8512),
    ("E-13", 2880, 8640),
    ("E-2", 2880, 8532),
    ("E-3", 2880, 8307),
    ("E-4", 2880, 8354),
    ("E-5", 2880, 8294),
    ("E-6", 2880, 8300),
    ("E-7", 2769, 8310),
    ("E-8", 2880, 8532),
    ("E-9", 2880, 8302),
    ("F-1", 2869, 8584),
    ("F-2", 2861, 8626),
    ("F-3", 2880, 8376),
    ("G-1", 2820, 8469),
    ("G-2", 2478, 7361),
    ("G-3", 2624, 7907),
    ("G-4", 2551, 7632),
    ("G-6", 2881, 8640),
    ("G-7", 2446, 8029),
    ("P-1", 2872, 8505),
    ("P-3", 2855, 8493),
    ("P-4", 2609, 7783),
    ("P-7", 2853, 8071),
    ("R-1", 2874, 7244),
    ("S-1", 2818, 7331),
    ("T-1", 2875, 8612),
    ("T-2", 2855, 8625),
    ("T-3", 2876, 8579),
)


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
        return _anomaly.remote(directory="SMAP", files=cls.FILES)

    @classmethod
    def load(cls, *, config: Config) -> SMAP:
        paths = cls.raw_files(config=config)
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"SMAP raw files do not exist: {missing}")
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
