import json

import numpy as np

from kairots.reasoning import TSQA, TSRBench
from kairots.reasoning.LLM import Config, _fits, config_from


def test_tsrbench_prompt_follows_the_official_template() -> None:
    row = {
        "question": "Which way?",
        "name_of_series": ["Price"],
        "timeseries": [[1.0, 2.5]],
        "choices": ["Up", "Down"],
        "answer": "A",
    }
    assert TSRBench.prompt(row=row) == (
        "Which way? Here are the time series 'Price': 1.00,2.50.  Select from the options below:"
        "A. Up\nB. Down\n\nOutput your reasoning and answer in JSON format."
    )
    # Perception rows carry the slots and options in the question.
    assert (
        TSRBench.prompt(row={"question": "See <ts><ts/>. A. x", "timeseries": [[1, 2]]})
        == "See 1,2. A. x"
    )


def test_tsrbench_scoring_skips_unparsable_responses() -> None:
    def answer(text: str) -> str:
        return json.dumps({"reasoning": "", "answer": text})

    assert TSRBench.correct(response=answer("(b)"), answer="B") == 1.0
    assert TSRBench.correct(response=answer("C) x"), answer="B") == 0.0
    assert TSRBench.correct(response=answer(""), answer="B") == 0.0
    assert TSRBench.correct(response="not json", answer="B") is None
    sample = TSRBench.Sample(task="t", dimension="D", prompt="", answer="A")
    metrics = TSRBench.score(
        results=[(sample, answer("A")), (sample, answer("B")), (sample, "x")]
    )
    assert metrics["accuracy"] == 50.0 and metrics["parsed"] == 100.0 * 2 / 3


def test_tsqa_discretizes_and_votes_like_chattime() -> None:
    values = TSQA.discretize(series=np.array([0.0, 5.0, 10.0]))
    # A value on a bin edge falls in the lower bin (`np.digitize(..., right=True)`).
    assert np.allclose(values, [-0.5001, -0.0001, 0.4999])
    sample = TSQA.Sample(
        row=0,
        feature="Trend",
        length=3,
        question="Q?",
        series=(0.0, 5.0, 10.0),
        answer="(b)",
    )
    assert "after analyzing the sequence: \nQ?" in TSQA.prompt(sample=sample)
    assert TSQA.choose(responses=["(b) up. (a)", "(a).", "none", "(b)"]) == "(b)"
    assert TSQA.choose(responses=["none"]) is None
    metrics = TSQA.score(results=[(sample, "(b)"), (sample, None)])
    assert metrics["accuracy/Trend/3"] == 50.0 and metrics["accuracy_cell_mean"] == 50.0


def test_reasoning_config_rejects_unknown_settings() -> None:
    assert config_from(
        values={"benchmark": "TSQA", "seeds": [1, 2]}, overrides={}
    ).seeds == (1, 2)
    try:
        Config(benchmark="FinTSR")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown benchmark accepted")


def test_prompts_longer_than_the_context_get_no_answer() -> None:
    class Tokenizer:
        def apply_chat_template(
            self, conversation: list[dict[str, str]], **_: object
        ) -> str:
            return conversation[0]["content"]

        def encode(self, text: str, **_: object) -> list[str]:
            return text.split()

    class Engine:
        def get_tokenizer(self) -> Tokenizer:
            return Tokenizer()

    conversations = [
        [{"role": "user", "content": " ".join("x" * n)}] for n in (3, 4, 5)
    ]
    assert _fits(
        engine=Engine(), conversations=conversations, template={}, limit=4
    ) == [True, False, False]
