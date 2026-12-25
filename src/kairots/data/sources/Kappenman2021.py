"""ERP CORE (Kappenman et al. 2021): trial classification for seven event-related potentials, one client per subject.

Title: ERP CORE: An Open Resource for Human Event-Related Potential Research
Authors: Kappenman et al.
Venue: NeuroImage, 2021
DOI: 10.1016/j.neuroimage.2020.117465
Preprint: 10.31234/osf.io/4azqm
Code: https://github.com/lucklab/ERP_CORE/tree/c18b43d70d791ca914d90410afe4ff06d6f7f429
ID: none
Family: Data > Source
Tasks: Classification
Granularity: 256 Hz (recorded at 1024 Hz)
Variates: 28
Clients: 40 subjects
Samples: 240 recordings (40 subjects, 6 tasks)
Download: Auto
Licence: CC BY-SA 4.0 in the licence file, CC BY 4.0 in the dataset description

`component` names the potential to load, and with it the task, the trials and the classes in label order:

- `P3`: a letter that is not the target, or is the target.
- `N170`: a face, a car, a scrambled face or a scrambled car.
- `MMN`: a standard tone that follows a standard, or a deviant tone.
- `N2pc`: a target on the left or on the right.
- `N400`: a word related or unrelated to the one before it.
- `LRP`: a correct response with the left or the right hand.
- `ERN`: a correct or an incorrect response.

`LRP` and `ERN` read the same flanker recording, one second around the response; the others take one second around the stimulus.
Trials, response-time limits, epochs, baselines and references follow the authors' published scripts.
Stimulus times move 26 ms later for the monitor delay, as in those scripts; the tones of `MMN` do not move.
The signal is resampled to 256 Hz, and each epoch loses its baseline mean.
The anti-aliasing filter is SciPy's `resample_poly` rather than EEGLAB's, which is a gray area.
The scripts then filter, remove eye movements with ICA, interpolate channels and reject artifacts by settings chosen per subject.
This source leaves those steps out.
P9 and P10 are the reference, so they are not among the 28 channels, which matches the scripts.
The paper averages trials and does not classify them, so `test_subjects` and `validation_subjects` are a choice of this source.
Only the selected subjects and task download, 52 to 104 MB per recording, from the NEMAR copy pinned at version 1.1.1.
That copy keeps the authors' recordings and merges the two flanker tasks into one.
"""

import csv
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile
from kairots.data.kinds.Panel import Panel
from kairots.data.sources._panel import panel_client

URL_ROOT = "https://data.nemar.org/nm000132/v1.1.1"
RECORDED_HZ = 1024
SAMPLING_HZ = 256
MONITOR_DELAY_MS = 26
INPUT_LENGTH = 256
SUBJECTS = tuple(f"sub-{number:03d}" for number in range(1, 41))
RECORDED = tuple(
    "FP1 F3 F7 FC3 C3 C5 P3 P7 P9 PO7 PO3 O1 Oz Pz CPz FP2 Fz F4 F8 FC4 FCz Cz C4 C6 "
    "P4 P8 P10 PO8 PO4 O2 HEOG_left HEOG_right VEOG_lower".split()
)
MASTOIDS = ("P9", "P10")
CHANNELS = tuple(name for name in RECORDED[:30] if name not in MASTOIDS)
CORRECT = 201


@dataclass(kw_only=True)
class Kappenman2021(Panel):
    GROUP = "Health"
    TASKS = ("Classification",)
    EXTRA = "signal"

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        name: str = "Kappenman2021"
        raw_path: str = "datasets/Kappenman2021/raw"
        input_channels: tuple[str, ...] = CHANNELS
        component: str = "P3"
        # Empty reads all 40 subjects.
        subjects: tuple[str, ...] = ()
        test_subjects: tuple[str, ...] = ()
        validation_subjects: tuple[str, ...] = ()
        input_length: int = INPUT_LENGTH
        num_classes: int = 0

        def __post_init__(self) -> None:
            if self.component not in PROTOCOLS:
                raise ValueError(
                    f"Kappenman2021 component is one of {', '.join(PROTOCOLS)}, "
                    f"not {self.component!r}"
                )
            chosen = set(self.subjects) or {*SUBJECTS}
            held_out = {*self.test_subjects, *self.validation_subjects}
            unknown = (chosen | held_out) - {*SUBJECTS}
            if unknown:
                raise ValueError(f"unknown Kappenman2021 subjects {sorted(unknown)}")
            if set(self.test_subjects) & set(self.validation_subjects):
                raise ValueError(
                    "Kappenman2021 test_subjects and validation_subjects overlap"
                )
            if not held_out <= chosen:
                raise ValueError(
                    "Kappenman2021 fold subjects must be among the loaded subjects"
                )
            if self.input_channels != CHANNELS:
                raise ValueError(
                    "Kappenman2021 input_channels are the 28 scalp channels"
                )
            if self.input_length != INPUT_LENGTH:
                raise ValueError("Kappenman2021 input_length is one second, 256 steps")
            classes = len(PROTOCOLS[self.component].classes)
            if self.num_classes not in (0, classes):
                raise ValueError(
                    f"Kappenman2021 {self.component} has {classes} classes"
                )
            self.num_classes = classes

    @classmethod
    def _subjects(cls, *, config: Config) -> list[str]:
        chosen = config.subjects or SUBJECTS
        return [subject for subject in SUBJECTS if subject in chosen]

    @classmethod
    def _records(cls, *, config: Config) -> list[str]:
        task = PROTOCOLS[config.component].task
        return [
            f"{subject}/eeg/{subject}_task-{task}_{ending}"
            for subject in cls._subjects(config=config)
            for ending in ("eeg.fdt", "events.tsv")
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
    def trials(
        cls, *, events: list[tuple[int, int]], protocol: Protocol
    ) -> list[tuple[int, int]]:
        """The `(sample, label)` of each trial the authors keep, from `(sample, code)` events."""
        labels = {
            code: label
            for label, codes in enumerate(protocol.classes.values())
            for code in codes
        }
        delay = MONITOR_DELAY_MS * RECORDED_HZ // 1000
        moved = protocol.stimuli or (*labels,)
        if protocol.answer_ms:
            events = [
                (sample + delay * (code in moved), code) for sample, code in events
            ]
        events = sorted(events)
        kept = []
        for index, (sample, code) in enumerate(events):
            if code not in labels:
                continue
            if protocol.stimuli:
                wanted, others = protocol.stimuli, events[:index]
            else:
                wanted, others = (CORRECT,), events[index + 1 :]
            if not protocol.answer_ms:
                # A standard counts only right after another standard.
                accepted = code == 70 or (index > 0 and events[index - 1][1] == 80)
            else:
                accepted = any(
                    other_code in wanted
                    and 200
                    <= abs(other - sample) * 1000 / RECORDED_HZ
                    <= protocol.answer_ms
                    for other, other_code in others
                )
            if accepted:
                kept.append((sample, labels[code]))
        return kept

    @classmethod
    def _epochs(
        cls, *, signal: Path, events: Path, component: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(trials, steps, channels)` microvolts and the label of each trial."""
        from scipy.signal import resample_poly

        protocol = PROTOCOLS[component]
        values = np.fromfile(signal, dtype="<f4")
        if len(values) % len(RECORDED):
            raise ValueError(
                f"{signal.name}: not a whole number of {len(RECORDED)}-channel steps"
            )
        values = values.reshape(-1, len(RECORDED))
        # Electrode offsets are large, so centring first keeps the filter's edges small.
        values = resample_poly(
            values - values.mean(axis=0, dtype=np.float64),
            1,
            RECORDED_HZ // SAMPLING_HZ,
            axis=0,
        )
        reference = RECORDED if component == "N170" else MASTOIDS
        values -= values[:, [RECORDED.index(name) for name in reference]].mean(
            axis=1, keepdims=True
        )
        values = values[:, [RECORDED.index(name) for name in CHANNELS]]
        with events.open(newline="", encoding="utf-8") as handle:
            # EEGLAB counts samples from 1.
            marks = [
                (int(row["sample"]) - 1, int(row["value"]))
                for row in csv.DictReader(handle, delimiter="\t")
            ]
        rate = SAMPLING_HZ / 1000
        first = ceil(protocol.begin_ms * rate)
        low, high = protocol.baseline_ms
        baseline = slice(ceil(low * rate) - first, floor(high * rate) - first + 1)
        epochs, labels = [], []
        for sample, label in cls.trials(events=marks, protocol=protocol):
            begin = int(sample * SAMPLING_HZ / RECORDED_HZ + 0.5) + first
            if begin < 0 or begin + INPUT_LENGTH > len(values):
                continue
            epoch = values[begin : begin + INPUT_LENGTH]
            epochs.append(epoch - epoch[baseline].mean(axis=0))
            labels.append(label)
        if not epochs:
            raise ValueError(f"{events.name}: no {component} trial")
        return np.stack(epochs).astype(np.float32), np.array(labels, dtype=np.int32)

    @classmethod
    def load(cls, *, config: Config) -> Kappenman2021:
        subjects = cls._subjects(config=config)
        paths = cls.raw_files(config=config)
        clients = []
        trials_per_subject: dict[str, int] = {}
        sample_id = 0
        for subject, signal, events in zip(
            subjects, paths[::2], paths[1::2], strict=True
        ):
            windows, labels = cls._epochs(
                signal=signal, events=events, component=config.component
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
                        windows=windows,
                        labels=labels,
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
                "raw_files": [str(path) for path in paths],
                "component": config.component,
                "classes": list(PROTOCOLS[config.component].classes),
                "subjects": subjects,
                "test_subjects": list(config.test_subjects),
                "validation_subjects": list(config.validation_subjects),
                "sampling_hz": SAMPLING_HZ,
                "trials_per_subject": trials_per_subject,
            },
        )


@dataclass(frozen=True, kw_only=True)
class Protocol:
    """How the authors cut one component out of its task."""

    task: str
    classes: dict[str, tuple[int, ...]]
    # The epoch lasts one second from here, in milliseconds from the event.
    begin_ms: int = -200
    baseline_ms: tuple[int, int] = (-200, 0)
    # A correct response must follow the stimulus by 200 ms to this long; 0 asks for none.
    answer_ms: int = 1000
    # Response-locked trials need one of these stimuli 200 to 1000 ms before.
    stimuli: tuple[int, ...] = ()


FLANKERS = (11, 12, 21, 22)
PROTOCOLS = {
    "P3": Protocol(
        task="P3",
        classes={
            "frequent": tuple(
                10 * target + letter
                for target in range(1, 6)
                for letter in range(1, 6)
                if letter != target
            ),
            "rare": (11, 22, 33, 44, 55),
        },
    ),
    "N170": Protocol(
        task="N170",
        classes={
            "face": tuple(range(1, 41)),
            "car": tuple(range(41, 81)),
            "scrambled face": tuple(range(101, 141)),
            "scrambled car": tuple(range(141, 181)),
        },
    ),
    "MMN": Protocol(
        task="MMN", classes={"standard": (80,), "deviant": (70,)}, answer_ms=0
    ),
    "N2pc": Protocol(
        task="N2pc",
        classes={"left": (111, 112, 211, 212), "right": (121, 122, 221, 222)},
    ),
    "N400": Protocol(
        task="N400",
        classes={"related": (211, 212), "unrelated": (221, 222)},
        answer_ms=1500,
    ),
    "LRP": Protocol(
        task="flankers",
        classes={"left": (111, 121), "right": (212, 222)},
        begin_ms=-800,
        baseline_ms=(-800, -600),
        stimuli=FLANKERS,
    ),
    "ERN": Protocol(
        task="flankers",
        classes={"correct": (111, 212, 121, 222), "incorrect": (211, 112, 221, 122)},
        begin_ms=-600,
        baseline_ms=(-400, -200),
        stimuli=FLANKERS,
    ),
}
