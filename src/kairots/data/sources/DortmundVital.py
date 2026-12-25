"""Dortmund Vital Study resting EEG (OpenNeuro ds005385): sex classification, one client per subject.

Title: Impact of Biological and Lifestyle Factors on Cognitive Aging and Work Ability in the Dortmund Vital Study: Protocol of an Interdisciplinary, Cross-sectional, and Longitudinal Study
Authors: Gajewski et al.
Venue: JMIR Research Protocols, 2022
DOI: 10.2196/32352
Preprint: none
Code: none
ID: 105965308
Family: Data > Source
Tasks: Classification
Granularity: 1000 Hz
Variates: 64
Clients: 608 subjects (208 in session 2)
Samples: 608 participants (376 F, 232 M)
Download: Auto
Licence: CC0

Resting-state EEG before and after a cognitive battery, eyes open and eyes closed, in two sessions about five years apart.
One recording is selected by `session`, `condition` and `acquisition`; the default is session 1, eyes closed, before the battery.
The 64 scalp EEG channels are read without the `Status` signal.
The release README warns the EDF physical min/max may contain invalid values, so the scaled values are not claimed as microvolts; standardise per recording.
The label is the subject's sex from `participants.tsv` (`F` is 0, `M` is 1), the same for every window of a subject.
Recordings are about three minutes, cut into `window_seconds` windows every `stride_seconds`.
The release defines no split, window or metric, so the window is a gray area.
`test_subjects` and `validation_subjects` hold whole subjects out, and the rest train, which is also a gray area.
Only the selected subjects download, about 24 MB per recording, from the OpenNeuro S3 bucket.
The host publishes no checksum list for the recordings, so none is pinned; the S3 prefix is unversioned, snapshot 1.0.3 at port time.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile, fetch
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._edf import read_edf
from kairots.data.sources._panel import panel_client

URL_ROOT = "https://s3.amazonaws.com/openneuro.org/ds005385"
PARTICIPANTS = RemoteFile(
    path="participants.tsv", urls=(f"{URL_ROOT}/participants.tsv",)
)
SAMPLING_HZ = 1000
SUBJECTS = tuple(f"sub-{number:03d}" for number in range(1, 609))
CHANNELS = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "FC5",
    "FC1",
    "FC2",
    "FC6",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "TP9",
    "CP5",
    "CP1",
    "CP2",
    "CP6",
    "TP10",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "PO9",
    "O1",
    "Oz",
    "O2",
    "PO10",
    "AF7",
    "AF3",
    "AF4",
    "AF8",
    "F5",
    "F1",
    "F2",
    "F6",
    "FT9",
    "FT7",
    "FC3",
    "FC4",
    "FT8",
    "FT10",
    "C5",
    "C1",
    "C2",
    "C6",
    "TP7",
    "CP3",
    "CPz",
    "CP4",
    "TP8",
    "P5",
    "P1",
    "P2",
    "P6",
    "PO7",
    "PO3",
    "POz",
    "PO4",
    "PO8",
)
CLASSES = ["F", "M"]
TASKS = ("EyesClosed", "EyesOpen")
ACQUISITIONS = ("pre", "post")


@dataclass(kw_only=True)
class DortmundVital(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "DortmundVital"
        raw_path: str = "datasets/DortmundVital/raw"
        input_channels: tuple[str, ...] = CHANNELS
        # Empty reads all 608 subjects.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        session: int = 1
        condition: str = "EyesClosed"
        acquisition: str = "pre"
        window_seconds: float = 2.0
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
                raise ValueError(f"unknown DortmundVital subjects {sorted(unknown)}")
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError(
                    "DortmundVital test_subjects and validation_subjects overlap"
                )
            if not set(self.test_subjects) <= set(chosen) or not set(
                self.validation_subjects
            ) <= set(chosen):
                raise ValueError(
                    "DortmundVital fold subjects must be among the loaded subjects"
                )
            if self.input_channels != CHANNELS:
                raise ValueError(
                    "DortmundVital input_channels are the 64 scalp EEG channels"
                )
            if self.session not in (1, 2):
                raise ValueError("DortmundVital session is 1 or 2")
            if self.condition not in TASKS:
                raise ValueError(f"DortmundVital condition is one of {TASKS}")
            if self.acquisition not in ACQUISITIONS:
                raise ValueError(f"DortmundVital acquisition is one of {ACQUISITIONS}")
            if self.window_seconds <= 0 or self.stride_seconds < 0:
                raise ValueError(
                    "DortmundVital needs window_seconds > 0, stride_seconds >= 0"
                )
            length = int(self.window_seconds * SAMPLING_HZ + 0.5)
            if self.input_length and self.input_length != length:
                raise ValueError("DortmundVital input_length follows window_seconds")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("DortmundVital num_classes is fixed by the release")

    @classmethod
    def _subjects(cls, *, config: Config) -> tuple[str, ...]:
        """The chosen subjects; only 208 of them came back for session 2."""
        chosen = config.subjects or SUBJECTS
        subjects = tuple(subject for subject in SUBJECTS if subject in chosen)
        if config.session == 1:
            return subjects
        path = fetch(remote=PARTICIPANTS, root=Path(config.raw_path))
        with path.open(newline="", encoding="utf-8") as handle:
            returned = {
                row["participant_id"]
                for row in csv.DictReader(handle, delimiter="\t")
                if row["session2"] == "yes"
            }
        named = {*config.subjects, *config.test_subjects, *config.validation_subjects}
        if named - returned:
            raise ValueError(
                f"DortmundVital subjects {sorted(named - returned)} have no session 2"
            )
        return tuple(subject for subject in subjects if subject in returned)

    @classmethod
    def _recording(cls, *, config: Config, subject: str) -> str:
        return (
            f"{subject}/ses-{config.session}/eeg/"
            f"{subject}_ses-{config.session}_task-{config.condition}"
            f"_acq-{config.acquisition}_eeg.edf"
        )

    @classmethod
    def _records(cls, *, config: Config) -> list[str]:
        return ["participants.tsv"] + [
            cls._recording(config=config, subject=subject)
            for subject in cls._subjects(config=config)
        ]

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [Path(config.raw_path) / path for path in cls._records(config=config)]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(path=path, urls=(f"{URL_ROOT}/{path}",))
            for path in cls._records(config=config)
        )

    @classmethod
    def load(cls, *, config: Config) -> DortmundVital:
        root = Path(config.raw_path)
        length = config.input_length
        stride = int(config.stride_seconds * SAMPLING_HZ + 0.5) or length
        sex: dict[str, str] = {}
        with (root / "participants.tsv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                sex[row["participant_id"]] = row["sex"]
        clients = []
        windows_per_subject: dict[str, int] = {}
        sample_id = 0
        for subject in cls._subjects(config=config):
            if subject not in sex or sex[subject] not in CLASSES:
                raise ValueError(f"{subject}: no F/M sex in participants.tsv")
            label = CLASSES.index(sex[subject])
            path = root / cls._recording(config=config, subject=subject)
            values, rate = read_edf(path=path, channels=CHANNELS)
            if rate != SAMPLING_HZ:
                raise ValueError(f"{path.name}: rate {rate} is not 1000 Hz")
            windows = [
                values[begin : begin + length]
                for begin in range(0, len(values) - length + 1, stride)
            ]
            stacked = (
                np.stack(windows)
                if windows
                else np.empty((0, length, len(CHANNELS)), dtype=np.float32)
            )
            labels = np.full(len(windows), label, dtype=np.int32)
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
                        labels=labels,
                        fold=fold,
                        first_sample=sample_id,
                    ),
                )
            )
            windows_per_subject[subject] = len(windows)
            sample_id += len(windows)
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
                "session": config.session,
                "condition": config.condition,
                "acquisition": config.acquisition,
                "sex": {
                    subject: sex[subject] for subject in cls._subjects(config=config)
                },
                "windows_per_subject": windows_per_subject,
            },
        )
