"""Sleep-EDF Database Expanded (Kemp, PhysioNet sleep-edfx 1.0.0): sleep staging of whole-night PSG, one client per subject.

Title: Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG
Authors: Kemp et al.
Venue: IEEE Transactions on Biomedical Engineering, 2000
DOI: 10.1109/10.867928
Preprint: none
Code: none
ID: 100405782
Family: Data > Source
Tasks: Classification
Granularity: 100 Hz
Variates: 2
Clients: 78 cassette subjects
Samples: 153 cassette recordings
Download: Auto
Licence: Open Data Commons Attribution License v1.0 (ODC-By 1.0)

The cassette study holds two home recordings of about 20 hours for most of its 78 subjects.
The telemetry study holds two hospital nights for each of 22 subjects, one after temazepam and one after placebo.
`study` selects one of them, and `recordings` narrows it to named nights such as `SC4001`.
Each 30-second epoch of the two EEG derivations is one sample, labelled from the hypnogram.
Rechtschaffen and Kales stages 3 and 4 merge into `n3`, and movement or unscored epochs drop, which is a gray area.
`trim_wake` keeps only the epochs from 30 minutes before the first sleep epoch to 30 minutes after the last.
The release defines no split, so `test_subjects` and `validation_subjects` hold whole subjects out as a gray area.
Only the selected recordings download, each file checked against the release `SHA256SUMS.txt`.
The full cassette study is about 7.6 GB, so a subset is the practical first run.
"""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from kairots.data._download import RemoteFile, fetch
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._edf import read_annotations, read_edf
from kairots.data.sources._panel import panel_client

URL_ROOT = "https://physionet.org/files/sleep-edfx/1.0.0"
SUMS = RemoteFile(
    path="SHA256SUMS.txt",
    urls=(f"{URL_ROOT}/SHA256SUMS.txt",),
    sha256="1bc88e19e2e921f7851d7cf61e31ceb8f6d670211ca546a323e9db5a77525edf",
)
SAMPLING_HZ = 100
EPOCH_SECONDS = 30
CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
CLASSES = ["wake", "rem", "n1", "n2", "n3"]
STAGES = {"W": 0, "R": 1, "1": 2, "2": 3, "3": 4, "4": 4}
STUDIES = {"cassette": "sleep-cassette", "telemetry": "sleep-telemetry"}


@dataclass(kw_only=True)
class SleepEDF(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "SleepEDF"
        raw_path: str = "datasets/SleepEDF/raw"
        input_channels: tuple[str, ...] = CHANNELS
        study: Literal["cassette", "telemetry"] = "cassette"
        # Empty reads every recording of the study.
        recordings: tuple[str, ...] = ()
        # Subject numbers as written in recording names, such as "00".
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        trim_wake: bool = False
        input_length: int = 0
        num_classes: int = len(CLASSES)

        def __post_init__(self) -> None:
            if self.input_channels != CHANNELS:
                raise ValueError("SleepEDF input_channels are the two EEG derivations")
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError(
                    "SleepEDF test_subjects and validation_subjects overlap"
                )
            length = EPOCH_SECONDS * SAMPLING_HZ
            if self.input_length and self.input_length != length:
                raise ValueError("SleepEDF input_length is one 30-second epoch")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("SleepEDF num_classes is fixed by the staging")

    @classmethod
    def _pairs(cls, *, config: Config) -> list[tuple[str, str, str]]:
        """`(recording, PSG path, hypnogram path)` for the selected nights."""
        sums = fetch(remote=SUMS, root=Path(config.raw_path))
        names = [
            line.split(maxsplit=1)[1]
            for line in sums.read_text(encoding="utf-8").splitlines()
        ]
        directory = STUDIES[config.study]
        pairs: dict[str, dict[str, str]] = {}
        for name in names:
            match = re.fullmatch(
                rf"{directory}/((?:SC4|ST7)\d{{3}})[A-Z0-9]{{2}}-(PSG|Hypnogram)\.edf",
                name,
            )
            if match:
                pairs.setdefault(match.group(1), {})[match.group(2)] = name
        chosen = config.recordings or tuple(sorted(pairs))
        unknown = set(chosen) - set(pairs)
        if unknown:
            raise ValueError(
                f"unknown SleepEDF {config.study} recordings {sorted(unknown)}"
            )
        held_out = set(config.test_subjects) | set(config.validation_subjects)
        unknown = held_out - {recording[3:5] for recording in chosen}
        if unknown:
            raise ValueError(
                f"SleepEDF fold subjects {sorted(unknown)} are not among the loaded recordings"
            )
        return [
            (recording, pairs[recording]["PSG"], pairs[recording]["Hypnogram"])
            for recording in sorted(chosen)
        ]

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [
            Path(config.raw_path) / path
            for _, psg, hypnogram in cls._pairs(config=config)
            for path in (psg, hypnogram)
        ]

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
            for _, psg, hypnogram in cls._pairs(config=config)
            for path in (psg, hypnogram)
        )

    @staticmethod
    def _epoch_labels(*, path: Path, epochs: int) -> np.ndarray:
        """One label per 30-second epoch, -1 where unscored or movement."""
        labels = np.full(epochs, -1, dtype=np.int32)
        for onset, duration, text in read_annotations(path=path):
            stage = text.removeprefix("Sleep stage ").strip()
            if stage not in STAGES:
                continue
            first = int(np.rint(onset / EPOCH_SECONDS))
            count = int(np.rint(duration / EPOCH_SECONDS))
            labels[first : first + count] = STAGES[stage]
        return labels

    @classmethod
    def load(cls, *, config: Config) -> SleepEDF:
        root = Path(config.raw_path)
        length = config.input_length
        per_subject: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        epochs_per_recording: dict[str, int] = {}
        for recording, psg, hypnogram in cls._pairs(config=config):
            values, rate = read_edf(path=root / psg, channels=CHANNELS)
            if rate != SAMPLING_HZ:
                raise ValueError(f"{psg}: rate {rate} is not 100 Hz")
            epochs = len(values) // length
            labels = cls._epoch_labels(path=root / hypnogram, epochs=epochs)
            keep = np.flatnonzero(labels >= 0)
            if config.trim_wake:
                asleep = keep[labels[keep] != 0]
                if len(asleep):
                    margin = 30 * 60 // EPOCH_SECONDS
                    keep = keep[
                        (keep >= asleep[0] - margin) & (keep <= asleep[-1] + margin)
                    ]
            windows = values[: epochs * length].reshape(epochs, length, len(CHANNELS))
            subject = recording[3:5]
            per_subject.setdefault(subject, []).append((windows[keep], labels[keep]))
            epochs_per_recording[recording] = len(keep)
        clients = []
        counts: Counter[str] = Counter()
        sample_id = 0
        for subject in sorted(per_subject):
            windows = np.concatenate([part[0] for part in per_subject[subject]])
            labels = np.concatenate([part[1] for part in per_subject[subject]])
            counts.update(CLASSES[label] for label in labels.tolist())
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
                        windows=windows,
                        labels=labels,
                        fold=fold,
                        first_sample=sample_id,
                    ),
                )
            )
            sample_id += len(labels)
        return cls(
            name=cls.__name__,
            input_channels=config.input_channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": CLASSES,
                "study": config.study,
                "recordings": sorted(epochs_per_recording),
                "subjects": sorted(per_subject),
                "test_subjects": list(config.test_subjects),
                "validation_subjects": list(config.validation_subjects),
                "sampling_hz": SAMPLING_HZ,
                "epoch_seconds": EPOCH_SECONDS,
                "epochs_per_recording": epochs_per_recording,
                "label_counts": dict(counts),
            },
        )
