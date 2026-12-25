"""CHB-MIT Scalp EEG (Shoeb, MIT 2009; PhysioNet chbmit 1.0.0): seizure detection or prediction, one client per case.

Granularity: 256 Hz
Variates: 18
Clients: 24 cases
Download: Auto
Data note: Scalp EEG cut into windows; seizure vs non-seizure labels, or preictal vs interictal with `target="prediction"`.

24 cases from 23 pediatric patients (chb21 is chb01 recorded 1.5 years later), 256 Hz, EDF files.
Each recording is cut into `window_seconds` windows every `stride_seconds` (default: no overlap) of the 18 bipolar channels every montage shares.
`band_pass` (low, high) Hz applies a zero-phase fourth-order Butterworth band-pass to each channel; `standardize` z-scores each channel of a recording.
`per_window` applies both to each window instead of each recording.
`standardize_windows` z-scores each channel of each window after the recording's filters and resampling.
`notch_hz` then removes that frequency with a zero-phase `iirnotch` (Q 30), and `resample_hz` resamples polyphase (`resample_poly`).
Windows are cut at the resampled rate; `amplitude_limit` drops every window with a channel beyond that many microvolts.
`validation_fraction` moves that random share of each case's training windows to validation, before undersampling.
`undersample_test` false keeps every background window of the test fold.
A window fully inside a seizure of the case's summary file is "seizure", one fully outside is "non_seizure", one crossing a boundary is dropped.
With `target="prediction"` the summary's file start times place every recording on one clock per case.
A window fully inside `[onset - horizon - preictal, onset - horizon)` of a seizure is "preictal" (label 1).
One at least `interictal_minutes` from every seizure is "interictal" (label 0); the rest are dropped.
`postictal_minutes` also drops that span after each seizure's end, even where it is preictal to the next one.
Per case, the last `ceil(0.2 * n)` of its n seizure recordings, in file order, and every recording after the first of them are the test fold.
With `test_cases`, those cases are wholly test and the others wholly train (subject-wise evaluation); `validation_cases` are wholly validation.
Each fold keeps all its seizure windows and `background_ratio` times as many non-seizure windows.
These are drawn by a fixed seed from the EDF headers, so only the drawn windows are read.
`per_channel` makes each channel of a window its own one-channel sample, `eeg`, with the window's label.
A recording lacking any of the 18 channels is skipped."""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Literal

import numpy as np
import polars as pl

from kairots.data._download import RemoteFile, fetch
from kairots.data.kinds.Panel import Panel
from kairots.limits import Range, check

URL_ROOT = "https://physionet.org/files/chbmit/1.0.0"
SUMS = RemoteFile(
    path="SHA256SUMS.txt",
    urls=(f"{URL_ROOT}/SHA256SUMS.txt",),
    sha256="f1698efeb9fef887e55cedf6eda13386d9a888db663aec48b2aa194b7b753d2b",
)
SAMPLING_HZ = 256
CLASSES = ["non_seizure", "seizure"]
CHANNELS = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FZ-CZ",
    "CZ-PZ",
)
CASES = tuple(f"chb{number:02d}" for number in range(1, 25))


@dataclass(kw_only=True)
class CHBMIT(Panel):
    GROUP = "Health"
    EXTRA = "signal"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Panel.Config):
        # The recordings' rate and case names; a source on this reader sets its own.
        RATE: ClassVar[int] = SAMPLING_HZ
        CASES: ClassVar[tuple[str, ...]] = CASES
        name: str = "CHBMIT"
        raw_path: str = "datasets/CHBMIT/raw"
        # EDF channels read; the samples' channels are these, or ("eeg",) per channel.
        montage: tuple[str, ...] = CHANNELS
        input_channels: tuple[str, ...] = ()
        # Empty reads all 24 cases.
        cases: tuple[str, ...] = ()
        window_seconds: Annotated[int, Range(low=1)] = 4
        # 0 steps by a whole window.
        stride_seconds: Annotated[float, Range(low=0)] = 0.0
        background_ratio: Annotated[float, Range(low=0)] = 1.0
        # Empty: no filter.
        band_pass: tuple[float, ...] = ()
        standardize: bool = False
        # Band-pass and z-score each window, not each recording.
        per_window: bool = False
        # Z-score each window after the recording's filters and resampling.
        standardize_windows: bool = False
        # 0: none. Applied after the band-pass, before resampling.
        notch_hz: float = 0.0
        # 0 keeps 256 Hz.
        resample_hz: int = 0
        # Microvolts; 0 keeps every window.
        amplitude_limit: float = 0.0
        validation_fraction: Annotated[float, Range(low=0, high=1, high_open=True)] = (
            0.0
        )
        undersample_test: bool = True
        test_cases: tuple[str, ...] = ()
        validation_cases: tuple[str, ...] = ()
        # "detection" (seizure vs not) or "prediction" (preictal vs interictal).
        target: Literal["detection", "prediction"] = "detection"
        # Prediction only: seizure prediction horizon, preictal span, interictal gap.
        horizon_minutes: float = 30.0
        preictal_minutes: float = 30.0
        interictal_minutes: float = 240.0
        postictal_minutes: Annotated[float, Range(low=0)] = 0.0
        per_channel: bool = False
        input_length: int = 0
        num_classes: int = 2

        def __post_init__(self) -> None:
            unknown = (
                set(self.cases) | set(self.test_cases) | set(self.validation_cases)
            )
            unknown -= set(self.cases or self.CASES)
            if unknown or set(self.cases) - set(self.CASES):
                raise ValueError(f"unknown CHB-MIT cases {sorted(unknown)}")
            check(self)
            if set(self.test_cases) & set(self.validation_cases):
                raise ValueError("CHBMIT test_cases and validation_cases overlap")
            if self.band_pass and len(self.band_pass) != 2:
                raise ValueError("CHBMIT band_pass is (low, high) Hz")
            if self.per_window and (self.notch_hz or self.resample_hz):
                raise ValueError("CHBMIT notch and resampling apply per recording")
            if self.standardize_windows and (self.standardize or self.per_window):
                raise ValueError("CHBMIT standardize_windows replaces standardize")
            if not self.input_channels:
                self.input_channels = ("eeg",) if self.per_channel else self.montage
            if self.input_channels != (("eeg",) if self.per_channel else self.montage):
                raise ValueError("CHBMIT input_channels follow montage and per_channel")
            if not self.input_length:
                self.input_length = self.window_seconds * (
                    self.resample_hz or self.RATE
                )

    @classmethod
    def _records(cls, *, config: Config) -> list[str]:
        """`chbNN/<file>` paths, summaries first per case."""
        sums = fetch(remote=SUMS, root=Path(config.raw_path))
        names = [
            line.split(maxsplit=1)[1]
            for line in sums.read_text(encoding="utf-8").splitlines()
        ]
        paths = []
        for case in config.cases or config.CASES:
            paths.append(f"{case}/{case}-summary.txt")
            paths += sorted(
                name
                for name in names
                if name.startswith(f"{case}/") and name.endswith(".edf")
            )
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
    def read_summary(cls, *, path: Path) -> dict[str, list[tuple[int, int]]]:
        """Seizure (start, end) seconds per EDF file name."""
        seizures: dict[str, list[tuple[int, int]]] = {}
        name = ""
        start = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("File Name:"):
                name = line.split(":", 1)[1].strip()
                seizures[name] = []
            elif match := re.match(r"Seizure( \d+)? Start Time:\s*(\d+)", line):
                start = int(match.group(2))
            elif match := re.match(r"Seizure( \d+)? End Time:\s*(\d+)", line):
                seizures[name].append((start, int(match.group(2))))
        return seizures

    @staticmethod
    def read_starts(*, path: Path) -> dict[str, int]:
        """Start second of each EDF file on one clock, from the summary's start times.

        A time earlier than the previous file's is on the next day."""
        starts: dict[str, int] = {}
        name = ""
        day = previous = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("File Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("File Start Time:"):
                hours, minutes, seconds = (
                    int(part) for part in line.split(":", 1)[1].strip().split(":")
                )
                clock = (hours % 24) * 3600 + minutes * 60 + seconds
                if clock + day < previous:
                    day += 86400
                previous = starts[name] = clock + day
        return starts

    @classmethod
    def read_header(cls, *, path: Path) -> tuple[list[str], int]:
        """Channel labels and steps of an EDF file, from its header alone."""
        with path.open("rb") as handle:
            head = handle.read(256)
            count = int(head[252:256])
            labels = handle.read(16 * count)
        names = [
            re.sub(r"-0$", "", labels[index * 16 : (index + 1) * 16].decode().strip())
            for index in range(count)
        ]
        return names, int(head[236:244]) * SAMPLING_HZ

    @classmethod
    def read_edf(cls, *, path: Path, channels: tuple[str, ...]) -> np.ndarray | None:
        """(steps, channels) physical values in microvolts, or None when a channel is absent.

        A repeated label (T8-P8) keeps its first signal."""
        raw = path.read_bytes()
        records = int(raw[236:244])
        count = int(raw[252:256])

        def field(*, offset: int, width: int) -> list[str]:
            start = 256 + offset * count
            return [
                raw[start + index * width : start + (index + 1) * width]
                .decode()
                .strip()
                for index in range(count)
            ]

        labels = [re.sub(r"-0$", "", label) for label in field(offset=0, width=16)]
        physical_min = np.array(field(offset=104, width=8), dtype=float)
        physical_max = np.array(field(offset=112, width=8), dtype=float)
        digital_min = np.array(field(offset=120, width=8), dtype=float)
        digital_max = np.array(field(offset=128, width=8), dtype=float)
        samples = [int(value) for value in field(offset=216, width=8)]
        if len(set(samples)) != 1 or samples[0] != SAMPLING_HZ:
            raise ValueError(f"{path.name}: expected {SAMPLING_HZ} samples per record")
        if any(channel not in labels for channel in channels):
            return None
        data = np.frombuffer(raw, dtype="<i2", offset=256 * (count + 1))
        data = data[: records * count * SAMPLING_HZ].reshape(
            records, count, SAMPLING_HZ
        )
        columns = [labels.index(channel) for channel in channels]
        digital = data[:, columns].transpose(0, 2, 1).reshape(-1, len(columns))
        gain = (physical_max - physical_min)[columns] / (digital_max - digital_min)[
            columns
        ]
        return ((digital - digital_min[columns]) * gain + physical_min[columns]).astype(
            np.float32
        )

    @staticmethod
    def _clean(
        *,
        values: np.ndarray,
        sections: np.ndarray | None,
        standardize: bool,
        notch_hz: float = 0.0,
        resample_hz: int = 0,
        rate: int = SAMPLING_HZ,
    ) -> np.ndarray:
        """Band-pass, notch, resample, then z-score each channel of `(steps, channels)` values."""
        if sections is not None:
            from scipy.signal import sosfiltfilt

            values = sosfiltfilt(sections, values, axis=0).astype(np.float32)
        if notch_hz:
            from scipy.signal import filtfilt, iirnotch

            numerator, denominator = iirnotch(notch_hz, 30.0, fs=rate)
            values = filtfilt(numerator, denominator, values, axis=0).astype(np.float32)
        if resample_hz:
            from scipy.signal import resample_poly

            common = math.gcd(resample_hz, rate)
            values = resample_poly(
                values, resample_hz // common, rate // common, axis=0
            ).astype(np.float32)
        if standardize:
            spread = values.std(axis=0)
            values = (values - values.mean(axis=0)) / np.where(spread, spread, 1)
        return values

    @staticmethod
    def _prediction_labels(
        *,
        config: Config,
        start: int,
        steps: int,
        events: list[tuple[int, int]],
        rate: int = SAMPLING_HZ,
    ) -> np.ndarray:
        """1 preictal, 0 interictal, -1 neither, per step (at `rate` Hz) of a file starting at `start` s."""
        seconds = start + np.arange(steps) / rate
        labels = np.zeros(steps, dtype=np.int8)
        gap = config.interictal_minutes * 60
        lead = config.horizon_minutes * 60
        span = config.preictal_minutes * 60
        after = config.postictal_minutes * 60
        for onset, end in events:
            labels[(seconds > onset - gap) & (seconds < end + gap)] = -1
        for onset, _ in events:
            labels[(seconds >= onset - lead - span) & (seconds < onset - lead)] = 1
        for onset, end in events:
            labels[(seconds >= onset) & (seconds < end + after)] = -1
        return labels

    @classmethod
    def load(cls, *, config: Config) -> CHBMIT:
        native = config.RATE
        rate = config.resample_hz or native
        if config.input_length != config.window_seconds * rate:
            raise ValueError("CHBMIT input_length must be window_seconds * the rate")
        length = config.input_length
        stride = int(config.stride_seconds * rate) or length
        sections: np.ndarray | None = None
        if config.band_pass:
            from scipy.signal import butter

            sections = np.asarray(
                butter(4, config.band_pass, btype="bandpass", fs=native, output="sos")
            )

        root = Path(config.raw_path)
        channels = config.input_channels
        generator = np.random.default_rng(0)
        clients = []
        sample_id = 0
        for case in config.cases or config.CASES:
            summary_path, *edf_paths = (
                root / path
                for path in cls._records(
                    config=cls.Config(cases=(case,), raw_path=config.raw_path)
                )
            )
            seizures = cls.read_summary(path=summary_path)
            starts: dict[str, int] = {}
            events: list[tuple[int, int]] = []
            if config.target == "prediction":
                starts = cls.read_starts(path=summary_path)
                # Seizure (onset, end) seconds on the case's clock.
                events = [
                    (starts[name] + begin, starts[name] + end)
                    for name, spans in seizures.items()
                    for begin, end in spans
                ]
            seizure_paths = [path for path in edf_paths if seizures.get(path.name)]
            test_count = math.ceil(0.2 * len(seizure_paths))
            first_test = (
                edf_paths.index(seizure_paths[-test_count])
                if test_count
                else len(edf_paths)
            )
            # (fold, label) -> (file index, first step) of each window, from headers.
            planned: dict[tuple[str, int], list[tuple[int, int]]] = {}
            for index, path in enumerate(edf_paths):
                present, steps = cls.read_header(path=path)
                if any(channel not in present for channel in config.montage):
                    continue
                # resample_poly's output length.
                steps = math.ceil(steps * rate / native)
                if case in config.validation_cases:
                    fold = "validation"
                elif config.test_cases:
                    fold = "test" if case in config.test_cases else "train"
                else:
                    fold = "test" if index >= first_test else "train"
                # Label per step; -1 drops any window touching it.
                inside = np.zeros(steps, dtype=np.int8)
                if config.target == "prediction":
                    inside = cls._prediction_labels(
                        config=config,
                        start=starts[path.name],
                        steps=steps,
                        events=events,
                        rate=rate,
                    )
                for start, end in seizures.get(path.name, []):
                    if config.target == "detection":
                        inside[start * rate : end * rate] = 1
                for begin in range(0, steps - length + 1, stride):
                    span = inside[begin : begin + length]
                    if span.min() == span.max() >= 0:
                        planned.setdefault((fold, int(span[0])), []).append(
                            (index, begin)
                        )
            cleaned: dict[int, np.ndarray] = {}

            def recording(*, index: int) -> np.ndarray:
                """One file's values, cleaned per recording unless per_window."""
                if index in cleaned:
                    return cleaned[index]
                values = cls.read_edf(path=edf_paths[index], channels=config.montage)
                assert values is not None
                if not config.per_window:
                    values = cls._clean(
                        values=values,
                        sections=sections,
                        standardize=config.standardize,
                        notch_hz=config.notch_hz,
                        resample_hz=config.resample_hz,
                        rate=native,
                    )
                if config.amplitude_limit:
                    # Rejection reads every candidate file; keep it for the cut below.
                    cleaned[index] = values
                return values

            if config.amplitude_limit:
                planned = {
                    key: [
                        (index, begin)
                        for index, begin in windows
                        if np.abs(recording(index=index)[begin : begin + length]).max()
                        <= config.amplitude_limit
                    ]
                    for key, windows in planned.items()
                }
            if config.validation_fraction:
                for label in (0, 1):
                    windows = planned.pop(("train", label), [])
                    moved = generator.random(len(windows)) < config.validation_fraction
                    planned[("train", label)] = [
                        window
                        for window, out in zip(windows, moved, strict=True)
                        if not out
                    ]
                    planned.setdefault(("validation", label), []).extend(
                        window
                        for window, out in zip(windows, moved, strict=True)
                        if out
                    )
            # (file index, first step, fold, label) of each kept window.
            chosen: list[tuple[int, int, str, int]] = []
            for fold in ("train", "validation", "test"):
                seizure = planned.get((fold, 1), [])
                background = planned.get((fold, 0), [])
                keep = (
                    len(background)
                    if fold == "test" and not config.undersample_test
                    else min(
                        len(background), int(config.background_ratio * len(seizure))
                    )
                )
                picked = generator.choice(len(background), size=keep, replace=False)
                chosen += [(*window, fold, 1) for window in seizure]
                chosen += [(*background[pick], fold, 0) for pick in sorted(picked)]
            # Read each needed file once.
            by_file: dict[int, list[int]] = {}
            for position, window in enumerate(chosen):
                by_file.setdefault(window[0], []).append(position)
            samples: list[np.ndarray] = [np.empty(0)] * len(chosen)
            for index, positions in sorted(by_file.items()):
                values = recording(index=index)
                for position in positions:
                    begin = chosen[position][1]
                    window = values[begin : begin + length].copy()
                    if config.per_window:
                        window = cls._clean(
                            values=window,
                            sections=sections,
                            standardize=config.standardize,
                            rate=native,
                        )
                    if config.standardize_windows:
                        window = cls._clean(
                            values=window, sections=None, standardize=True
                        )
                    samples[position] = window
                cleaned.pop(index, None)
            labels = [window[3] for window in chosen]
            folds = [window[2] for window in chosen]
            if samples and config.per_channel:
                samples = [window.T[..., None] for window in samples]
                labels = np.repeat(labels, len(config.montage)).tolist()
                folds = np.repeat(folds, len(config.montage)).tolist()
                samples = [np.concatenate(samples)]
            if samples:
                values = np.concatenate(samples).reshape(-1, length, len(channels))
                count = len(values)
                values = values.reshape(-1, len(channels))
                frame = pl.DataFrame(
                    {
                        "sample": np.repeat(
                            np.arange(sample_id, sample_id + count, dtype=np.int32),
                            length,
                        ),
                        "step": np.tile(np.arange(length, dtype=np.int32), count),
                        "fold": np.repeat(folds, length),
                        "label": np.repeat(np.array(labels, dtype=np.int32), length),
                        **dict(zip(channels, values.T, strict=True)),
                    }
                )
                sample_id += count
                clients.append((case, frame))
        return cls(
            name=cls.__name__,
            input_channels=channels,
            timestamps={},
            clients=clients,
            manifest_fields={
                "raw_files": [str(path) for path in cls.raw_files(config=config)],
                "classes": (
                    ["interictal", "preictal"]
                    if config.target == "prediction"
                    else CLASSES
                ),
            },
        )
