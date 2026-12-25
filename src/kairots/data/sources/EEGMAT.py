"""EEG During Mental Arithmetic Tasks (Zyma, PhysioNet eegmat 1.0.0): rest against serial subtraction, one client per subject.

Title: Electroencephalograms during Mental Arithmetic Task Performance
Authors: Zyma et al.
Venue: Data, 2019
DOI: 10.3390/data4010014
Preprint: none
Code: none
ID: 110057062
Family: Data > Source
Tasks: Classification
Granularity: 500 Hz
Variates: 19
Clients: 36 subjects
Samples: 72 recordings
Download: Auto
Licence: Open Data Commons Attribution License v1.0 (ODC-By 1.0)

Each subject has a background recording (`_1`, label `rest`) and a mental arithmetic recording (`_2`, label `arithmetic`).
The 19 scalp EEG channels are read in microvolts, without the ear reference, ECG or annotation signals.
Recordings are artifact-free segments of varying length, cut into `window_seconds` windows every `stride_seconds`.
The release defines no split, window or metric, so the window is a gray area.
`test_subjects` and `validation_subjects` hold whole subjects out, and the rest train, which is also a gray area.
`subject-info.csv` gives each subject's count quality, kept in the manifest as `count_quality`.
Only the selected subjects download, each file checked against the release `SHA256SUMS.txt`.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile, fetch
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._edf import read_edf
from kairots.data.sources._panel import panel_client

URL_ROOT = "https://physionet.org/files/eegmat/1.0.0"
SUMS = RemoteFile(
    path="SHA256SUMS.txt",
    urls=(f"{URL_ROOT}/SHA256SUMS.txt",),
    sha256="85c71151495c8543e80fd48559cb62eca7b6c407ed5e96c8e490db7ecabf1fa0",
)
SAMPLING_HZ = 500
SUBJECTS = tuple(f"Subject{number:02d}" for number in range(36))
CHANNELS = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "F7",
    "F8",
    "T3",
    "T4",
    "C3",
    "C4",
    "T5",
    "T6",
    "P3",
    "P4",
    "O1",
    "O2",
    "Fz",
    "Cz",
    "Pz",
)
CLASSES = ["rest", "arithmetic"]


@dataclass(kw_only=True)
class EEGMAT(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "EEGMAT"
        raw_path: str = "datasets/EEGMAT/raw"
        input_channels: tuple[str, ...] = CHANNELS
        # Empty reads all 36 subjects.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        window_seconds: float = 4.0
        # 0 steps by a whole window.
        stride_seconds: float = 0.0
        input_length: int = 0
        num_classes: int = len(CLASSES)

        def __post_init__(self) -> None:
            chosen = self.subjects or SUBJECTS
            unknown = (
                set(chosen) | set(self.test_subjects) | set(self.validation_subjects)
            ) - set(SUBJECTS)
            if unknown:
                raise ValueError(f"unknown EEGMAT subjects {sorted(unknown)}")
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError("EEGMAT test_subjects and validation_subjects overlap")
            if not set(self.test_subjects) <= set(chosen) or not set(
                self.validation_subjects
            ) <= set(chosen):
                raise ValueError(
                    "EEGMAT fold subjects must be among the loaded subjects"
                )
            if self.input_channels != CHANNELS:
                raise ValueError("EEGMAT input_channels are the 19 scalp EEG channels")
            if self.window_seconds <= 0 or self.stride_seconds < 0:
                raise ValueError("EEGMAT needs window_seconds > 0, stride_seconds >= 0")
            length = int(self.window_seconds * SAMPLING_HZ + 0.5)
            if self.input_length and self.input_length != length:
                raise ValueError("EEGMAT input_length follows window_seconds")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("EEGMAT num_classes is fixed by the release")

    @classmethod
    def _subjects(cls, *, config: Config) -> tuple[str, ...]:
        chosen = config.subjects or SUBJECTS
        return tuple(subject for subject in SUBJECTS if subject in chosen)

    @classmethod
    def _records(cls, *, config: Config) -> list[str]:
        paths = ["subject-info.csv"]
        for subject in cls._subjects(config=config):
            paths += [f"{subject}_1.edf", f"{subject}_2.edf"]
        return paths

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [Path(config.raw_path) / path for path in cls._records(config=config)]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        # The pinned checksum list holds every file's sha256.
        sums = fetch(remote=SUMS, root=Path(config.raw_path))
        digests = {
            name: digest
            for digest, name in (
                line.split(maxsplit=1)
                for line in sums.read_text(encoding="utf-8").splitlines()
            )
        }
        return tuple(
            RemoteFile(path=path, urls=(f"{URL_ROOT}/{path}",), sha256=digests[path])
            for path in cls._records(config=config)
        )

    @classmethod
    def load(cls, *, config: Config) -> EEGMAT:
        root = Path(config.raw_path)
        length = config.input_length
        stride = int(config.stride_seconds * SAMPLING_HZ + 0.5) or length
        labels_edf = tuple(f"EEG {channel}" for channel in CHANNELS)
        quality: dict[str, int] = {}
        with (root / "subject-info.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                quality[row["Subject"]] = int(row["Count quality"])
        clients = []
        windows_per_subject: dict[str, int] = {}
        sample_id = 0
        for subject in cls._subjects(config=config):
            windows = []
            labels = []
            for suffix, label in (("_1", 0), ("_2", 1)):
                values, rate = read_edf(
                    path=root / f"{subject}{suffix}.edf", channels=labels_edf
                )
                if rate != SAMPLING_HZ:
                    raise ValueError(
                        f"{subject}{suffix}.edf: rate {rate} is not 500 Hz"
                    )
                for begin in range(0, len(values) - length + 1, stride):
                    windows.append(values[begin : begin + length])
                    labels.append(label)
            stacked = np.stack(windows) if windows else np.empty((0, length, 19))
            fold = (
                "test"
                if subject in config.test_subjects
                else "validation"
                if subject in config.validation_subjects
                else "train"
            )
            clients.append(
                (
                    subject,
                    panel_client(
                        channels=CHANNELS,
                        windows=stacked,
                        labels=np.array(labels),
                        fold=fold,
                        first_sample=sample_id,
                    ),
                )
            )
            windows_per_subject[subject] = len(labels)
            sample_id += len(labels)
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": CLASSES,
                "subjects": list(cls._subjects(config=config)),
                "test_subjects": list(config.test_subjects),
                "validation_subjects": list(config.validation_subjects),
                "sampling_hz": SAMPLING_HZ,
                "count_quality": {
                    subject: quality[subject]
                    for subject in cls._subjects(config=config)
                    if subject in quality
                },
                "windows_per_subject": windows_per_subject,
            },
        )
