"""Load synthetic time-series questions and their reference answers.

Title: ChatTime: A Unified Multimodal Time Series Foundation Model Bridging Numerical and Textual Data
Authors: Wang et al.
Venue: AAAI Conference on Artificial Intelligence, 2025
DOI: none
Preprint: arXiv:2412.11376v1
Code: none
ID: 2421
Family: Reasoning > Benchmark
Tasks: Time-series question answering

Reference: the paper and ForestsKing/ChatTime (`model/model.py`, `utils/prompt.py`, `utils/tools.py`).
Data: `ChengsenWang/TSQA`, one CSV of 3,000 questions per feature (Trend, Volatility, Seasonality, Outliers) and length (64, 128, 256, 512).
Each question has three options, `(a)` to `(c)`.

The split is the paper's.
ChatTime was fine-tuned on 25,600 of these questions, released in `ChengsenWang/ChatTime-1-Finetune-100K`, and tested on the other 22,400.
The released fine-tuning file holds each question as text with its series already discretized.
`split` finds every fine-tuning question in the CSV by its text and its discretized series.
The match is exact up to rounding: the largest difference is one bin.
The matched rows are `train` and the rest are `test`.

Prompts follow ChatTime's analysis template.
The series is min-max scaled to [-0.5, 0.5] and snapped to one of 10,000 bins, each value written `###v###` with four decimals.
ChatTime samples 8 answers (temperature 1, top-k 100, top-p 1, 16 new tokens).
Each answer is cut at its first period and its first `(a)`, `(b)` or `(c)` is taken; the most common answer wins.
The official code raises on an answer with no option; here it counts as no answer, and a question with none is wrong.
"""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kairots.data._download import RemoteFile, fetch

DATA = RemoteFile(
    path="TSQA.csv",
    urls=(
        "https://huggingface.co/datasets/ChengsenWang/TSQA/resolve/5f9565d441f7e5fa6c3635f0686386065c662f6d/TSQA.csv",
    ),
    sha256="49759d7713a3a98478ff4e30f71324c449b9b88255578c1facd651fe97a7fdce",
)
FINETUNE = RemoteFile(
    path="ChatTime-1-Finetune-100K.csv",
    urls=(
        "https://huggingface.co/datasets/ChengsenWang/ChatTime-1-Finetune-100K/resolve/74cd618727eecec1f181fcfd8d64c01802d96211/ChatTime-1-Finetune-100K.csv",
    ),
    sha256="e1a6956acc43634b33afc304a2bcf601ccc2da8a301b16004cbfdda1d1154e5c",
)
SPLIT_FILE = "train_rows.json"
TRAIN_ROWS = 25_600
SYSTEM = "You are a helpful assistant that performs time series analysis. The user will provide a sequence and you will respond to the questions based on this sequence."
INSTRUCTION = (
    "Please answer the following question carefully after analyzing the sequence: {}"
)
TEMPLATE = "{}\n\n### Instruction:\n{}\n\n### Input:\n{}\n\n### Response:\n{}"
# official code (`Discretizer`): 10,001 bin edges on [-1, 1].
EDGES = np.linspace(-1, 1, 10_001)
_MIDDLES = (EDGES[1:] + EDGES[:-1]) / 2
CENTERS = np.concatenate((_MIDDLES[:1], _MIDDLES, _MIDDLES[-1:]))


@dataclass(frozen=True, kw_only=True)
class Sample:
    row: int
    feature: str
    length: int
    question: str
    series: tuple[float, ...]
    answer: str


def discretize(*, series: np.ndarray) -> np.ndarray:
    """official code: min-max scale to [-0.5, 0.5], then the center of each value's bin."""
    low, high = series.min(), series.max()
    scaled = (series - low) / (high - low if high > low else 1.0) - 0.5
    return CENTERS[np.digitize(scaled, EDGES, right=True)]


def serialize(*, series: np.ndarray) -> str:
    return " ".join(f"###{value:.4f}###" for value in series)


def prompt(*, sample: Sample) -> str:
    """ChatTime's analysis prompt, with the response left empty."""
    values = discretize(series=np.asarray(sample.series))
    # The released fine-tuning text puts the question on its own line after the instruction.
    return TEMPLATE.format(
        SYSTEM,
        INSTRUCTION.format("\n" + sample.question.strip()),
        serialize(series=values),
        "",
    )


def _read(*, path: Path) -> list[Sample]:
    import polars as pl

    frame = pl.read_csv(path)
    return [
        Sample(
            row=index,
            feature=row["Task"],
            length=int(row["Size"]),
            question=row["Question"],
            series=tuple(json.loads(row["Series"])),
            answer=row["Answer"],
        )
        for index, row in enumerate(frame.iter_rows(named=True))
    ]


def _train_rows(*, samples: list[Sample], finetune: Path) -> list[int]:
    """Rows of the fine-tuning questions: same question, same length, nearest discretized series."""
    import polars as pl

    groups: dict[tuple[str, int], tuple[list[int], np.ndarray]] = {}
    for sample in samples:
        key = (sample.question.strip(), sample.length)
        rows, _ = groups.setdefault(key, ([], np.empty(0)))
        rows.append(sample.row)
    for key, (rows, _) in groups.items():
        groups[key] = (
            rows,
            np.stack(
                [discretize(series=np.asarray(samples[row].series)) for row in rows]
            ),
        )
    pattern = re.compile(
        r"after analyzing the sequence: \n(.*?)\n\n### Input:\n(.*?)\n\n### Response:",
        re.S,
    )
    texts = pl.read_csv(finetune)["text"]
    found: set[int] = set()
    for text in texts:
        match = pattern.search(text)
        if match is None:
            continue
        values = np.array(
            [float(value) for value in re.findall(r"###(.*?)###", match.group(2))]
        )
        rows, table = groups[(match.group(1).strip(), len(values))]
        distance = np.abs(table - values).max(axis=1)
        nearest = int(distance.argmin())
        if distance[nearest] > 1e-3:
            raise ValueError(
                f"a fine-tuning question has no TSQA row (off by {distance[nearest]})"
            )
        found.add(rows[nearest])
    if len(found) != TRAIN_ROWS:
        raise ValueError(
            f"expected {TRAIN_ROWS} fine-tuning rows, matched {len(found)}"
        )
    return sorted(found)


def load(*, data_dir: str | Path, split: str) -> list[Sample]:
    """`train` (ChatTime's 25,600 fine-tuning questions) or `test` (the other 22,400)."""
    if split not in ("train", "test"):
        raise ValueError("TSQA split is 'train' or 'test'")
    root = Path(data_dir)
    samples = _read(path=fetch(remote=DATA, root=root))
    cache = root / SPLIT_FILE
    if not cache.is_file():
        rows = _train_rows(samples=samples, finetune=fetch(remote=FINETUNE, root=root))
        cache.write_text(json.dumps(rows), encoding="utf-8")
    train = set(json.loads(cache.read_text(encoding="utf-8")))
    return [sample for sample in samples if (sample.row in train) == (split == "train")]


def choose(*, responses: list[str]) -> str | None:
    """official code (`analyze`): each response up to its first period, its first option, then the most common one."""
    options = []
    for response in responses:
        found = re.findall(r"\([abc]\)", response.split(".")[0] + ".")
        if found:
            options.append(found[0])
    # statistics.mode, as the official code: the first of equally common options.
    return Counter(options).most_common(1)[0][0] if options else None


def score(*, results: list[tuple[Sample, str | None]]) -> dict[str, float]:
    """Accuracy (%) per feature and length (the cells of the paper's Table 6), per feature, their cell mean (its average accuracy) and the pooled accuracy."""
    cells: dict[str, list[float]] = {}
    features: dict[str, list[float]] = {}
    for sample, choice in results:
        value = float(choice == sample.answer)
        cells.setdefault(f"{sample.feature}/{sample.length}", []).append(value)
        features.setdefault(sample.feature, []).append(value)
    metrics = {
        f"accuracy/{key}": 100.0 * sum(values) / len(values)
        for key, values in {**cells, **features}.items()
    }
    if cells:
        metrics["accuracy_cell_mean"] = sum(
            metrics[f"accuracy/{key}"] for key in cells
        ) / len(cells)
        every = [value for values in cells.values() for value in values]
        metrics["accuracy"] = 100.0 * sum(every) / len(every)
    return metrics
