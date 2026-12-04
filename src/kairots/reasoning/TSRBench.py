"""Load multiple-choice questions about time series.

Title: TSRBench: A Comprehensive Multi-task Multi-modal Time Series Reasoning Benchmark for Generalist Models
Authors: Yu et al.
Venue: International Conference on Machine Learning, 2026
DOI: none
Preprint: arXiv:2601.18744v2
Code: none
ID: 19760
Family: Reasoning > Benchmark
Tasks: Time-series reasoning

Reference: the paper and tianyi-lab/TSRBench (text-input open-source path, `inference/text_opensource` and `evaluation/evaluate.py`).
Data: the released test set `umd-zhou-lab/TSRBench`; there is no training split.
The four dimensions are Perception (4 sub-tasks in one file), Reasoning (7), Prediction (2) and Decision-Making (2).

Prompts are built as the official script builds them.
The series are written into the question, comma-separated with two decimals when the first value is a float.
The model must answer with a JSON object holding `reasoning` and `answer`.
The score is the first character of `answer`, stripped of `,$ *()`, compared with the gold letter.
A response that does not parse is skipped, so it counts neither right nor wrong.
A prompt that leaves no room to answer gets no response and is skipped too, as the official server rejects it.
Overall accuracy pools every scored question.

The released script fails on rows whose fields differ from its template.
Perception rows have no `choices` or series names: their question already holds the `<ts><ts/>` slots and the options.
Numerical-reasoning rows have no series names: they get one `'Time Series'` slot.
Rows with more series than slots fill the slots in order; the official loop raises there.
These lines are commented `official code fails:`.
"""

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kairots.data._download import RemoteFile, fetch

REVISION = "de20bef327be628cb79fc8f93965ba904470f3fc"
BASE = f"https://huggingface.co/datasets/umd-zhou-lab/TSRBench/resolve/{REVISION}/"
# file -> (sha256, dimension)
FILES = {
    "perception/perception.jsonl": (
        "a47e933f62dd6cf7ddaf9556f264daca4f5ae5ed639dd3164d0b6d2b81e0303c",
        "Perception",
    ),
    "reasoning/etiological_reasoning.jsonl": (
        "1f3dce8abe67f8b0df609022dacf0c899f86baed2baca59a16b30fe95f7cc989",
        "Reasoning",
    ),
    "reasoning/causal_reasoning.jsonl": (
        "6b64686b14eaad15f3fad355910939cc925ecc2009ab174357b9ddc8032da9c7",
        "Reasoning",
    ),
    "reasoning/abductive_reasoning.jsonl": (
        "4eb3ef5269a06e14e1a7a33db0797e5b39d4366a46d052d5561f8eda2f8400f3",
        "Reasoning",
    ),
    "reasoning/temporal_relation_reasoning.jsonl": (
        "c39f182046e962f8fb022dfa53ccf1d5ea863e1484f692a3e0319976136c774c",
        "Reasoning",
    ),
    "reasoning/numerical_reasoning.jsonl": (
        "3afb173538bf919fbd05a319d12f933d44f3e35c22ba4c5d7fda634b6789bb7b",
        "Reasoning",
    ),
    "reasoning/deductive_reasoning.jsonl": (
        "992512dc85aa0b88c4919968a2f15b9fde55d3fda1dfe7f85125dba249836712",
        "Reasoning",
    ),
    "reasoning/inductive_reasoning.jsonl": (
        "44dbc25e307a71de4ca32a046dcca272dfc9d90a05538858e590ea42a347ce6d",
        "Reasoning",
    ),
    "prediction/time_series_forecasting.jsonl": (
        "3989e00637156234692bc5a98ae26bc11b7ea4ab6ebca1ed8889a5b13d3b91dc",
        "Prediction",
    ),
    "prediction/event_prediction.jsonl": (
        "ab21af890047f5ce1a63148a2524476292d66c5e14874cc75e6f2e65a20643f1",
        "Prediction",
    ),
    "decision/qualitative_decision.jsonl": (
        "0114656d1d048d14da7830b4afee91126ef2d4ca86cf4f774e1949a66f22c280",
        "Decision-Making",
    ),
    "decision/quantitative_decision.jsonl": (
        "ed42aa982cc5d4840628c45bcb29d79225abdcc613ff86954a80aa65f90a3489",
        "Decision-Making",
    ),
}
# Perception sub-tasks by the released `category` (its "Anolmaly" spelling kept).
PERCEPTION = {
    "Pattern Recognition": "pattern_recognition",
    "Noise Understanding": "noise_understanding",
    "Anolmaly Detection": "anomaly_detection",
    "Similarity Analysis": "similarity_analysis",
}
# official code: the JSON schema every response must follow.
SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Step-by-step reasoning process",
        },
        "answer": {"type": "string", "description": "Final answer as a single letter"},
    },
    "required": ["reasoning", "answer"],
}
LETTERS = "ABCDEFG"


@dataclass(frozen=True, kw_only=True)
class Sample:
    task: str
    dimension: str
    prompt: str
    answer: str


def download(*, data_dir: Path) -> None:
    for name, (sha256, _) in FILES.items():
        fetch(
            remote=RemoteFile(path=name, urls=(BASE + name,), sha256=sha256),
            root=data_dir,
        )


def _values(*, series: Any) -> list[Any]:
    # Series are lists, or lists written as strings.
    return ast.literal_eval(series) if isinstance(series, str) else list(series)


def _fill(*, question: str, series: list[list[Any]]) -> str:
    """official code: values joined by commas, two decimals when the first value of the first series is a float."""
    parts = question.split("<ts><ts/>")
    floats = isinstance(series[0][0], float)
    prompt = parts[0]
    # official code fails: more series than slots; the slots are filled in order.
    for values, tail in zip(series, parts[1:], strict=False):
        prompt += ",".join(f"{value:.2f}" if floats else f"{value}" for value in values)
        prompt += tail
    return prompt


def _choices(*, choices: Any) -> str:
    if isinstance(choices, str):
        choices = ast.literal_eval(choices)
    if isinstance(choices, dict):
        return "\n" + "".join(f"{key}. {choices[key]}\n" for key in sorted(choices))
    return "".join(
        f"{LETTERS[index]}. {value}\n" for index, value in enumerate(choices)
    )


def prompt(*, row: dict[str, Any]) -> str:
    """The user prompt of one row (`text_inference_opensource.py`)."""
    series = [_values(series=values) for values in row["timeseries"]]
    if "choices" not in row:
        # official code fails: perception rows carry slots and options in the question.
        return _fill(question=row["question"], series=series)
    names = row.get("name_of_series")
    if isinstance(names, str):
        names = ast.literal_eval(names)
    # official code fails: numerical-reasoning rows name no series.
    names = names or ["Time Series"]
    question = row["question"] + " Here are the time series"
    for name in names:
        question += f""" '{name}': <ts><ts/>. """
    question += (
        " Select from the options below:"
        + _choices(choices=row["choices"])
        + "\nOutput your reasoning and answer in JSON format."
    )
    return _fill(question=question, series=series)


def abductive_prompt(*, row: dict[str, Any]) -> tuple[str, str]:
    """(prompt, answer) of an abductive row (`text_inference_opensource_abductive.py`)."""
    context = row["context"]
    question = row["multiple_choice_question"]
    data = row["numerical_time_series"]
    times = context["history_times"] + context["future_times"]
    team_a = data["wp_Team A"]["history"] + data["wp_Team A"]["future"]
    team_b = data["wp_Team B"]["history"] + data["wp_Team B"]["future"]
    past = "Past Events (History):\n" + "".join(
        f"- {time}: {event}\n"
        for time, event in zip(
            context["history_times"], context["history_events"], strict=True
        )
    )
    future = "Future Events:\n" + "".join(
        f"- {time}: {event}\n"
        for time, event in zip(
            context["future_times"], context["future_events"], strict=True
        )
    )
    table = "\nTime Series Data (Win Probability):\n"
    table += "Time | Team A Win Prob | Team B Win Prob\n" + "-" * 60 + "\n"
    for index, time in enumerate(times):
        table += f"{time} | {team_a[index]:.3f} | {team_b[index]:.3f}\n"
    options = "\nOptions:\n" + "".join(
        f"{LETTERS[index]}. {choice}\n"
        for index, choice in enumerate(question["choices"])
    )
    text = (
        "You are an expert in basketball game analysis. Your task is to perform abductive reasoning.\n"
        "Given a sequence of past events, future events, and corresponding time series data from a game, determine the most plausible event that occurred in between to link them.\n\n"
        "--- CONTEXT ---\n"
        f"{past.strip()}\n"
        "\n... [A CRITICAL EVENT HAPPENED HERE] ...\n\n"
        f"{future.strip()}\n\n"
        f"{table.strip()}\n\n"
        "--- TASK ---\n"
        f"{question['question']}\n"
        f"{options.strip()}\n\n"
        "Based on the context, events, and time series data, what is the most likely event that happened? Please respond with a JSON object containing your reasoning and answer: "
        '{"reasoning": "your step-by-step thinking", "answer": "X"}.'
    )
    return text, question["answer"]


def load(*, data_dir: str | Path) -> list[Sample]:
    root = Path(data_dir)
    download(data_dir=root)
    samples = []
    for name, (_, dimension) in FILES.items():
        task = Path(name).stem
        for line in (root / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if task == "abductive_reasoning":
                text, answer = abductive_prompt(row=row)
            else:
                text, answer = prompt(row=row), str(row["answer"])
            samples.append(
                Sample(
                    task=PERCEPTION[row["category"]] if "category" in row else task,
                    dimension=dimension,
                    prompt=text,
                    answer=answer,
                )
            )
    return samples


def correct(*, response: str, answer: str) -> float | None:
    """official code (`evaluate_MCQ`): 1.0 or 0.0, or None when the response has no parsable `answer`."""
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("answer"), str):
        return None
    letter = parsed["answer"]
    for character in ",$ *()":
        letter = letter.replace(character, "")
    letter = letter.strip()
    if not letter:
        return 0.0
    return float(letter[0].lower() == answer.lower())


def score(*, results: list[tuple[Sample, str]]) -> dict[str, float]:
    """Accuracy (%) per task and dimension, overall (every scored question pooled), and the parsed share."""
    scored: dict[str, list[float]] = {}
    groups: dict[str, list[float]] = {}
    parsed = 0
    for sample, response in results:
        value = correct(response=response, answer=sample.answer)
        if value is None:
            continue
        parsed += 1
        scored.setdefault(sample.task, []).append(value)
        groups.setdefault(sample.dimension, []).append(value)
    metrics = {
        f"accuracy/{key}": 100.0 * sum(values) / len(values)
        for key, values in {**scored, **groups}.items()
    }
    every = [value for values in scored.values() for value in values]
    if every:
        metrics["accuracy"] = 100.0 * sum(every) / len(every)
    metrics["parsed"] = 100.0 * parsed / max(len(results), 1)
    return metrics
