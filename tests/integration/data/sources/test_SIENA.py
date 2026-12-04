from pathlib import Path

import numpy as np

from kairots.data.sources.SIENA import PAIRS, SIENA

SECONDS = 300
ELECTRODES = [
    "Fp1",
    "F7",
    "T3",
    "T5",
    "O1",
    "F3",
    "C3",
    "P3",
    "FP2",
    "F4",
    "C4",
    "P4",
    "O2",
    "F8",
    "T4",
    "T6",
]


def _write_edf(*, path: Path, start: str, seed: int) -> np.ndarray:
    """One-second records: 16 EEG signals at 512 Hz and SpO2 at 1 Hz; physical = digital / 10."""
    labels = [f"EEG {name}" for name in ELECTRODES] + ["SPO2"]
    rates = [512] * 16 + [1]
    count = len(labels)
    digital = np.random.default_rng(seed).integers(
        -1000, 1000, size=(SECONDS, 16, 512), dtype=np.int16
    )

    def fields(*, values: list[str], width: int) -> bytes:
        return b"".join(value.ljust(width).encode() for value in values)

    header = (
        b" " * 168
        + b"01.01.16"
        + start.encode()
        + b" " * 52
        + str(SECONDS).ljust(8).encode()
        + b"1".ljust(8)
        + str(count).ljust(4).encode()
    )
    header += (
        fields(values=labels, width=16)
        + b" " * 80 * count
        + b"uV".ljust(8) * count
        + fields(values=["-3276.8"] * count, width=8)
        + fields(values=["3276.7"] * count, width=8)
        + fields(values=["-32768"] * count, width=8)
        + fields(values=["32767"] * count, width=8)
        + b" " * 80 * count
        + fields(values=[str(rate) for rate in rates], width=8)
        + b" " * 32 * count
    )
    records = np.concatenate(
        [digital.reshape(SECONDS, -1), np.full((SECONDS, 1), 97, dtype=np.int16)],
        axis=1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + records.astype("<i2").tobytes())
    return digital


def test_bipolar_pairs_wrapped_clock_and_prediction_labels(
    workspace_tmp_path: Path,
) -> None:
    raw = workspace_tmp_path / "raw"
    digital = _write_edf(path=raw / "PN06" / "PN06-1.edf", start="23.59.00", seed=0)
    (raw / "PN06" / "Seizures-list-PN06.txt").write_text(
        "Seizure n 1\nFile name: PNO6-1.edf\nRegistration start time: 23.59.00\n"
        "Seizure start time:00.02.20\nSeizure end time: 00.02.40\n",
        encoding="utf-8",
    )
    (raw / "SHA256SUMS.txt").write_text(
        "0 PN06/Seizures-list-PN06.txt\n0 PN06/PN06-1.edf\n", encoding="utf-8"
    )
    config = SIENA.Config(
        raw_path=str(raw),
        cases=("PN06",),
        download=False,
        window_seconds=4,
        horizon_minutes=0,
        preictal_minutes=1,
        interictal_minutes=1,
        background_ratio=100,
        undersample_test=False,
    )
    assert SIENA.read_summary(path=raw / "PN06" / "Seizures-list-PN06.txt") == {
        "PN06-1.edf": [(200, 220)]
    }
    [(name, frame)] = SIENA.load(config=config).clients
    assert name == "PN06" and config.input_length == 2048
    samples = frame.group_by("sample", maintain_order=True).first()
    counts = samples.group_by("fold", "label").len().sort("fold", "label").rows()
    # Preictal [140, 200): 15 windows; interictal before 140 (35) and from 280 (5).
    assert counts == [("test", 0, 40), ("test", 1, 15)]
    first = frame.filter(frame["sample"] == 0).sort("step").select(PAIRS).to_numpy()
    # Preictal windows come first: sample 0 starts at second 140.
    physical = digital[140:141].transpose(0, 2, 1).reshape(-1, 16) * 0.1
    index = {name.upper(): position for position, name in enumerate(ELECTRODES)}
    # FP1-F7 and T8-P8 (T4 - T6 in SIENA's names).
    assert np.allclose(
        first[:512, 0], physical[:, index["FP1"]] - physical[:, index["F7"]], atol=1e-3
    )
    assert np.allclose(
        first[:512, 14], physical[:, index["T4"]] - physical[:, index["T6"]], atol=1e-3
    )
