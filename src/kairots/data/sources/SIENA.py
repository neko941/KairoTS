"""Siena Scalp EEG (Detti et al., Processes 2020; PhysioNet siena-scalp-eeg 1.0.0): seizure prediction, one client per patient.

Granularity: 512 Hz
Variates: 16
Clients: 14 patients
Download: Auto

14 adult patients, 512 Hz referential EDF recordings, read with CHB-MIT's windowing, filters, folds and labels (`CHBMIT`).
Each `montage` pair is the difference of its two referential electrodes, as CG-MambaNet matches the 16 CHB-MIT bipolar pairs on SIENA.
Electrodes match case-insensitively (some files write `EEG FP2`), with the older names T3, T5, T4 and T6 for T7, P7, T8 and P8.
A seizure list gives clock times; onsets are placed on each recording's EDF header start time.
The EDF dates are anonymized, so the recordings of one patient cannot be ordered in time: each recording keeps its own clock.
An interictal gap therefore only counts seizures in the same recording.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np

from kairots.data._download import RemoteFile, fetch
from kairots.data.sources.CHBMIT import CHANNELS, CHBMIT

URL_ROOT = "https://physionet.org/files/siena-scalp-eeg/1.0.0"
SUMS = RemoteFile(
    path="SHA256SUMS.txt",
    urls=(f"{URL_ROOT}/SHA256SUMS.txt",),
    sha256="855450dd7c7b1ea40c042a195eff8385994e6718b1c4c17951498ada78d5e568",
)
SAMPLING_HZ = 512
PATIENTS = tuple(
    f"PN{number:02d}" for number in (0, 1, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 16, 17)
)
# The 16 pairs every CHB-MIT case and SIENA patient share (CG-MambaNet).
PAIRS = CHANNELS[:16]
# 10-10 names on SIENA's older 10-20 labels.
RENAMED = {"T7": "T3", "P7": "T5", "T8": "T4", "P8": "T6"}
# Recordings a seizure list names differently from the release.
ALIASES = {"PN01.edf": "PN01-1.edf", "PN11-.edf": "PN11-1.edf"}
# Separates recordings' clocks: far beyond any interictal gap.
APART_SECONDS = 10**7


@dataclass(kw_only=True)
class SIENA(CHBMIT):
    GROUP = "Health"
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(CHBMIT.Config):
        RATE: ClassVar[int] = SAMPLING_HZ
        CASES: ClassVar[tuple[str, ...]] = PATIENTS
        name: str = "SIENA"
        raw_path: str = "datasets/SIENA/raw"
        montage: tuple[str, ...] = PAIRS
        target: Literal["detection", "prediction"] = "prediction"

    @staticmethod
    def _sums(*, config: CHBMIT.Config) -> list[tuple[str, str]]:
        """(sha256, path) of every released file."""
        sums = fetch(remote=SUMS, root=Path(config.raw_path))
        return [
            (digest, name)
            for digest, name in (
                line.split(maxsplit=1)
                for line in sums.read_text(encoding="utf-8").splitlines()
            )
        ]

    @classmethod
    def _records(cls, *, config: CHBMIT.Config) -> list[str]:
        """`PNxx/<file>` paths, the seizure list first per patient."""
        names = [name for _, name in cls._sums(config=config)]
        paths = []
        for case in config.cases or config.CASES:
            paths.append(f"{case}/Seizures-list-{case}.txt")
            paths += sorted(
                name
                for name in names
                if name.startswith(f"{case}/") and name.endswith(".edf")
            )
        return paths

    @classmethod
    def remote_files(cls, *, config: CHBMIT.Config) -> tuple[RemoteFile, ...]:
        digests = {name: digest for digest, name in cls._sums(config=config)}
        return tuple(
            RemoteFile(path=path, urls=(f"{URL_ROOT}/{path}",), sha256=digests[path])
            for path in cls._records(config=config)
        )

    @staticmethod
    def _clock(*, text: str) -> int:
        """Seconds after midnight of `hh.mm.ss` or `hh:mm:ss`."""
        hours, minutes, seconds = (
            int(part) for part in re.split(r"[.:]", text.strip())
        )
        return hours * 3600 + minutes * 60 + seconds

    @classmethod
    def read_summary(cls, *, path: Path) -> dict[str, list[tuple[int, int]]]:
        """Seizure (start, end) seconds after each recording's EDF start, per EDF file name."""
        seizures: dict[str, list[tuple[int, int]]] = {}
        name = ""
        start = onset = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if match := re.match(r"\s*File name:\s*(\S+)", line, re.IGNORECASE):
                name = match.group(1).replace("PNO", "PN0")
                name = ALIASES.get(name, name)
                seizures[name] = []
                head = (path.parent / name).read_bytes()[:256]
                start = cls._clock(text=head[176:184].decode())
            elif match := re.match(
                r"\s*(Seizure )?(start|end) time:\s*([\d.:]+)", line, re.IGNORECASE
            ):
                # Seconds after the EDF start; a clock time past midnight wraps.
                offset = (cls._clock(text=match.group(3)) - start) % 86400
                if match.group(2).lower() == "start":
                    onset = offset
                else:
                    seizures[name].append((onset, offset))
        return seizures

    @staticmethod
    def read_starts(*, path: Path) -> dict[str, int]:
        """One clock per recording: the anonymized EDF dates cannot order them."""
        recordings = sorted(path.parent.glob("*.edf"))
        return {
            recording.name: index * APART_SECONDS
            for index, recording in enumerate(recordings)
        }

    @staticmethod
    def _electrodes(*, labels: list[str]) -> dict[str, int]:
        """Signal index per upper-case electrode name of `EEG <name>` labels."""
        return {
            label.removeprefix("EEG ").strip().upper(): index
            for index, label in enumerate(labels)
            if label.startswith("EEG ")
        }

    @staticmethod
    def _pair(*, pair: str) -> tuple[str, str]:
        first, second = pair.split("-")
        return (
            RENAMED.get(first, first).upper(),
            RENAMED.get(second, second).upper(),
        )

    @classmethod
    def read_header(cls, *, path: Path) -> tuple[list[str], int]:
        """Montage pairs whose electrodes the file holds, and its steps, from the header alone."""
        with path.open("rb") as handle:
            head = handle.read(256)
            count = int(head[252:256])
            labels = [handle.read(16).decode().strip() for _ in range(count)]
        electrodes = cls._electrodes(labels=labels)
        pairs = [
            pair
            for pair in PAIRS
            if all(name in electrodes for name in cls._pair(pair=pair))
        ]
        return pairs, int(head[236:244]) * SAMPLING_HZ

    @classmethod
    def read_edf(cls, *, path: Path, channels: tuple[str, ...]) -> np.ndarray | None:
        """(steps, pairs) bipolar microvolts, or None when an electrode is absent."""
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

        electrodes = cls._electrodes(labels=field(offset=0, width=16))
        pairs = [cls._pair(pair=pair) for pair in channels]
        if any(name not in electrodes for pair in pairs for name in pair):
            return None
        physical_min = np.array(field(offset=104, width=8), dtype=float)
        physical_max = np.array(field(offset=112, width=8), dtype=float)
        digital_min = np.array(field(offset=120, width=8), dtype=float)
        digital_max = np.array(field(offset=128, width=8), dtype=float)
        samples = np.array([int(value) for value in field(offset=216, width=8)])
        data = np.frombuffer(raw, dtype="<i2", offset=256 * (count + 1))
        data = data[: records * samples.sum()].reshape(records, samples.sum())
        # Signals of differing rates (SpO2, heart rate) share each record.
        starts = np.concatenate(([0], samples.cumsum()[:-1]))

        def signal(*, name: str) -> np.ndarray:
            index = electrodes[name]
            if samples[index] != SAMPLING_HZ:
                raise ValueError(f"{path.name}: {name} is not {SAMPLING_HZ} Hz")
            digital = data[:, starts[index] : starts[index] + SAMPLING_HZ].reshape(-1)
            gain = (physical_max[index] - physical_min[index]) / (
                digital_max[index] - digital_min[index]
            )
            return (digital - digital_min[index]) * gain + physical_min[index]

        return np.stack(
            [signal(name=first) - signal(name=second) for first, second in pairs],
            axis=1,
        ).astype(np.float32)
