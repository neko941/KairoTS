"""Answer a reasoning benchmark with an LLM served by vLLM, then score it as the benchmark's official code does.

`benchmark` is `TSRBench` (chat prompts, a JSON-schema answer) or `TSQA` (ChatTime's raw-text prompt, 8 sampled answers).
Each seed is one full pass; metrics are written per seed.
It needs the `vllm` extra and imports it only when a run starts."""

import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from kairots.reasoning import TSQA, TSRBench

BENCHMARKS = ("TSRBench", "TSQA")


@dataclass(kw_only=True)
class Config:
    name: str = "LLM"
    benchmark: str = "TSRBench"
    model: str = "Qwen/Qwen3-1.7B"
    # A Hugging Face commit of `model`; empty takes the latest.
    revision: str = ""
    data_dir: str = "datasets/TSRBench"
    # TSQA only: the split to answer.
    split: str = "test"
    seeds: tuple[int, ...] = (0,)
    dtype: str = "auto"
    tensor_parallel: int = 1
    max_model_length: int = 32_768
    gpu_memory_utilization: float = 0.85
    # TSRBench: new tokens per answer; 0 lets an answer run to the context limit,
    # as the official vLLM server does when the request sets no limit.
    max_tokens: int = 0
    # Questions kept per task (smoke runs only); 0 keeps all.
    samples_per_task: int = 0
    runs_dir: str = "runs"

    def __post_init__(self) -> None:
        if self.benchmark not in BENCHMARKS:
            raise ValueError(f"reasoning benchmark must be one of {BENCHMARKS}")
        if self.split not in ("train", "test"):
            raise ValueError("reasoning split is 'train' or 'test'")
        if not self.seeds:
            raise ValueError("reasoning seeds must not be empty")


def _subset(*, samples: list[Any], key: str, per_task: int) -> list[Any]:
    if not per_task:
        return samples
    counts: dict[str, int] = {}
    kept = []
    for sample in samples:
        group = getattr(sample, key)
        if counts.get(group, 0) < per_task:
            counts[group] = counts.get(group, 0) + 1
            kept.append(sample)
    return kept


def _engine(*, config: Config, seed: int) -> Any:
    try:
        from vllm import LLM  # pyright: ignore[reportMissingImports]
    except ImportError as error:  # pragma: no cover - depends on the extra
        raise ImportError(
            "reasoning needs the `vllm` extra: pip install -e .[vllm]"
        ) from error
    return LLM(
        model=config.model,
        revision=config.revision or None,
        dtype=config.dtype,
        tensor_parallel_size=config.tensor_parallel,
        max_model_len=config.max_model_length,
        gpu_memory_utilization=config.gpu_memory_utilization,
        seed=seed,
    )


def _json_answers(
    *, config: Config, engine: Any, prompts: list[str], seed: int
) -> list[str]:
    """official code: chat completions with the model's default sampling, `reasoning_effort` low, and the answer schema enforced."""
    from vllm import SamplingParams  # pyright: ignore[reportMissingImports]

    defaults = engine.get_default_sampling_params()
    options = {
        key: getattr(defaults, key)
        for key in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")
    }
    try:
        from vllm.sampling_params import StructuredOutputsParams  # pyright: ignore[reportMissingImports]

        options["structured_outputs"] = StructuredOutputsParams(json=TSRBench.SCHEMA)
    except ImportError:  # pragma: no cover - vLLM before 0.11
        from vllm.sampling_params import GuidedDecodingParams  # pyright: ignore[reportMissingImports]

        options["guided_decoding"] = GuidedDecodingParams(json=TSRBench.SCHEMA)
    parameters = SamplingParams(
        **options, seed=seed, max_tokens=config.max_tokens or None
    )
    template = {"reasoning_effort": "low"}
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    fits = _fits(
        engine=engine,
        conversations=conversations,
        template=template,
        limit=config.max_model_length,
    )
    outputs = iter(
        engine.chat(
            [c for c, ok in zip(conversations, fits, strict=True) if ok],
            parameters,
            chat_template_kwargs=template,
        )
    )
    # official code: the server rejects a prompt that leaves no room to answer; that question gets no answer.
    return [next(outputs).outputs[0].text if ok else "" for ok in fits]


def _fits(
    *, engine: Any, conversations: list[Any], template: dict[str, str], limit: int
) -> list[bool]:
    """Whether each chat prompt leaves at least one token of `limit` for the answer."""
    tokenizer = engine.get_tokenizer()
    fits = []
    for conversation in conversations:
        text = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True, **template
        )
        fits.append(len(tokenizer.encode(text, add_special_tokens=False)) < limit)
    if not all(fits):
        print(f"{fits.count(False)} prompts exceed {limit} tokens and get no answer")
    return fits


def _sampled_answers(*, engine: Any, prompts: list[str], seed: int) -> list[list[str]]:
    """official code (ChatTime `analyze`): 8 samples, temperature 1, top-k 100, top-p 1, 16 new tokens."""
    from vllm import SamplingParams  # pyright: ignore[reportMissingImports]

    parameters = SamplingParams(
        n=8, temperature=1.0, top_k=100, top_p=1.0, max_tokens=16, seed=seed
    )
    outputs = engine.generate(prompts, parameters)
    return [[choice.text for choice in output.outputs] for output in outputs]


def run(*, config: Config) -> dict[str, Any]:
    started = time.perf_counter()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = (
        Path(config.runs_dir)
        / f"{config.benchmark}-{config.model.split('/')[-1]}-{stamp}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    if config.benchmark == "TSRBench":
        samples: list[Any] = _subset(
            samples=TSRBench.load(data_dir=config.data_dir),
            key="task",
            per_task=config.samples_per_task,
        )
    else:
        samples = _subset(
            samples=TSQA.load(data_dir=config.data_dir, split=config.split),
            key="feature",
            per_task=config.samples_per_task,
        )
    metrics: dict[str, Any] = {}
    # One engine for every seed: each request carries its own sampling seed.
    engine = _engine(config=config, seed=config.seeds[0])
    for seed in config.seeds:
        records = []
        if config.benchmark == "TSRBench":
            texts = _json_answers(
                config=config,
                engine=engine,
                prompts=[s.prompt for s in samples],
                seed=seed,
            )
            metrics[f"seed{seed}"] = TSRBench.score(
                results=list(zip(samples, texts, strict=True))
            )
            records = [
                {"task": s.task, "answer": s.answer, "response": text}
                for s, text in zip(samples, texts, strict=True)
            ]
        else:
            responses = _sampled_answers(
                engine=engine,
                prompts=[TSQA.prompt(sample=s) for s in samples],
                seed=seed,
            )
            choices = [TSQA.choose(responses=texts) for texts in responses]
            metrics[f"seed{seed}"] = TSQA.score(
                results=list(zip(samples, choices, strict=True))
            )
            records = [
                {"row": s.row, "answer": s.answer, "choice": choice, "responses": texts}
                for s, choice, texts in zip(samples, choices, responses, strict=True)
            ]
        with (run_dir / f"predictions-seed{seed}.jsonl").open(
            "w", encoding="utf-8"
        ) as file:
            file.writelines(json.dumps(record) + "\n" for record in records)
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
    return {
        "run_dir": str(run_dir),
        "metrics": metrics,
        "wall_seconds": time.perf_counter() - started,
    }


def config_from(*, values: dict[str, Any], overrides: dict[str, Any]) -> Config:
    known = {item.name for item in fields(Config)}
    merged = {**values, **overrides}
    unknown = set(merged) - known
    if unknown:
        raise ValueError(f"unknown reasoning settings: {sorted(unknown)}")
    if "seeds" in merged:
        merged["seeds"] = tuple(merged["seeds"])
    return Config(**merged)
