"""Individual imagery (Scherer et al. 2015, BNCI 004-2015): five mental tasks, one client per subject.

Title: Individually Adapted Imagery Improves Brain-Computer Interface Performance in End-Users with Disability
Authors: Scherer et al.
Venue: PLOS ONE, 2015
DOI: 10.1371/journal.pone.0123727
Preprint: none
Code: none
ID: 120390600
Family: Data > Source
Tasks: Classification
Granularity: 256 Hz
Variates: 30
Clients: 9 subjects
Samples: 18 sessions
Download: Auto
Licence: CC BY-NC-ND 4.0

Nine end-users with disability performed word association, mental subtraction, spatial navigation, right-hand motor imagery and feet motor imagery.
Each subject has two sessions on different days, 200 trials per session, 40 per class.
The 30 scalp EEG channels are read in microvolts.
Trial starts mark the fixation cross; the cue runs from 3 seconds and imagery ends at 10 seconds.
Windows start at `offset_seconds` and run for `window_seconds`.
The release defines no split or metric, so subject-held-out folds are a gray area.
Only the selected subjects download, about 125 MB each.
The host publishes no checksums, so downloads are size-checked only, which is a gray area.
The licence is recorded from the BNCI database metadata; the data is fetched from the original host and never redistributed.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._mat import load_mat
from kairots.data.sources._panel import panel_client

URL_ROOTS = (
    "https://lampx.tugraz.at/~bci/database/004-2015",
    "https://bnci-horizon-2020.eu/database/data-sets/004-2015",
)
SAMPLING_HZ = 256
SUBJECTS = ("A", "C", "D", "E", "F", "G", "H", "J", "L")
CHANNELS = (
    "AFz",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "FC3",
    "FCz",
    "FC4",
    "T3",
    "C3",
    "Cz",
    "C4",
    "T4",
    "CP3",
    "CPz",
    "CP4",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO3",
    "PO4",
    "O1",
    "O2",
)
CLASSES = ["word", "subtraction", "navigation", "hand", "feet"]


@dataclass(kw_only=True)
class Scherer2015(Panel):
    GROUP = "Health"
    EXTRA = "signal"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "Scherer2015"
        raw_path: str = "datasets/Scherer2015/raw"
        input_channels: tuple[str, ...] = CHANNELS
        # Empty reads all 9 subjects.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        offset_seconds: float = 3.0
        window_seconds: float = 7.0
        input_length: int = 0
        num_classes: int = len(CLASSES)

        def __post_init__(self) -> None:
            chosen = self.subjects or SUBJECTS
            unknown = (
                set(chosen) | set(self.test_subjects) | set(self.validation_subjects)
            ) - set(SUBJECTS)
            if unknown:
                raise ValueError(f"unknown Scherer2015 subjects {sorted(unknown)}")
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError(
                    "Scherer2015 test_subjects and validation_subjects overlap"
                )
            if not set(self.test_subjects) <= set(chosen) or not set(
                self.validation_subjects
            ) <= set(chosen):
                raise ValueError(
                    "Scherer2015 fold subjects must be among the loaded subjects"
                )
            if self.input_channels != CHANNELS:
                raise ValueError(
                    "Scherer2015 input_channels are the 30 scalp EEG channels"
                )
            if self.offset_seconds < 0 or self.window_seconds <= 0:
                raise ValueError(
                    "Scherer2015 needs offset_seconds >= 0, window_seconds > 0"
                )
            length = int(self.window_seconds * SAMPLING_HZ + 0.5)
            if self.input_length and self.input_length != length:
                raise ValueError("Scherer2015 input_length follows window_seconds")
            self.input_length = length
            if self.num_classes != len(CLASSES):
                raise ValueError("Scherer2015 num_classes is fixed by the release")

    @classmethod
    def _subjects(cls, *, config: Config) -> tuple[str, ...]:
        chosen = config.subjects or SUBJECTS
        return tuple(subject for subject in SUBJECTS if subject in chosen)

    @classmethod
    def raw_files(cls, *, config: Config) -> list[Path]:
        return [
            Path(config.raw_path) / f"{subject}.mat"
            for subject in cls._subjects(config=config)
        ]

    @classmethod
    def remote_files(cls, *, config: Config) -> tuple[RemoteFile, ...]:
        return tuple(
            RemoteFile(
                path=f"{subject}.mat",
                urls=tuple(f"{root}/{subject}.mat" for root in URL_ROOTS),
            )
            for subject in cls._subjects(config=config)
        )

    @classmethod
    def load(cls, *, config: Config) -> Scherer2015:
        root = Path(config.raw_path)
        length = config.input_length
        offset = int(config.offset_seconds * SAMPLING_HZ + 0.5)
        clients = []
        trials_per_subject: dict[str, int] = {}
        skipped = 0
        sample_id = 0
        for subject in cls._subjects(config=config):
            sessions = load_mat(path=root / f"{subject}.mat")["data"]
            if not isinstance(sessions, np.ndarray):
                sessions = np.array([sessions], dtype=object)
            windows = []
            labels = []
            for session in sessions.flat:
                values = np.asarray(session.X, dtype=np.float32)
                if values.ndim != 2 or values.shape[1] != len(CHANNELS):
                    raise ValueError(
                        f"{subject}.mat: session signal shape {values.shape} "
                        f"is not (steps, {len(CHANNELS)})"
                    )
                if int(session.fs) != SAMPLING_HZ:
                    raise ValueError(f"{subject}.mat: rate {session.fs} is not 256 Hz")
                starts = np.atleast_1d(np.asarray(session.trial, dtype=int))
                trial_labels = np.atleast_1d(np.asarray(session.y, dtype=int))
                if len(starts) != len(trial_labels):
                    raise ValueError(f"{subject}.mat: trial starts and labels differ")
                for start, label in zip(starts, trial_labels, strict=True):
                    if not 1 <= label <= len(CLASSES):
                        raise ValueError(f"{subject}.mat: unknown label {label}")
                    # Trial starts are 1-indexed samples at the fixation cross.
                    begin = int(start) - 1 + offset
                    if begin < 0 or begin + length > len(values):
                        skipped += 1
                        continue
                    windows.append(values[begin : begin + length])
                    labels.append(int(label) - 1)
            stacked = (
                np.stack(windows)
                if windows
                else np.empty((0, length, len(CHANNELS)), dtype=np.float32)
            )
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
            trials_per_subject[subject] = len(labels)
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
                "trials_per_subject": trials_per_subject,
                "skipped_trials": skipped,
            },
        )
