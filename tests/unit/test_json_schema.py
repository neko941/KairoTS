"""The config JSON Schema accepts every shipped config and flags out-of-limit fields."""

import json
from pathlib import Path

import jsonschema
import pytest

from kairots.__main__ import main
from kairots.config.json_schema import build

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def validator() -> jsonschema.Draft202012Validator:
    schema = build()
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def _errors(*, validator: jsonschema.Draft202012Validator, values: dict) -> list[str]:
    return [error.message for error in validator.iter_errors(values)]


def test_every_shipped_config_meets_the_schema(
    validator: jsonschema.Draft202012Validator,
) -> None:
    paths = sorted((ROOT / "configs").rglob("*.json"))
    assert len(paths) > 400
    failing = {
        str(path.relative_to(ROOT)): messages
        for path in paths
        if (
            messages := _errors(
                validator=validator,
                values=json.loads(path.read_text(encoding="utf-8")),
            )
        )
    }
    assert not failing


def test_the_schema_flags_limits_unknown_fields_and_names(
    validator: jsonschema.Draft202012Validator,
) -> None:
    base = json.loads(
        (ROOT / "configs/examples/classification/HAR70Plus.json").read_text()
    )
    assert not _errors(validator=validator, values=base)
    cases = {
        # Range(low=0, high=1, high_open=True) on ClassTimeRatio.validation_ratio.
        ("data", "split", "validation_ratio", 1.0): "maximum",
        ("data", "split", "gap", -1): "minimum",
        ("data", "split", "test_ratios", 0.2): "Additional properties",
        ("model", "name", "DLinearr"): "is not one of",
    }
    for (*path, field, value), expected in cases.items():
        values = json.loads(json.dumps(base))
        holder = values
        for part in path:
            holder = holder[part]
        holder[field] = value
        messages = _errors(validator=validator, values=values)
        assert any(
            expected in message or "less than" in message or "greater" in message
            for message in messages
        ), (field, messages)
    schema = build()
    split = schema["$defs"]["data/splits"]["ClassTimeRatio"]["properties"]
    assert split["validation_ratio"]["exclusiveMaximum"] == 1
    assert split["validation_ratio"]["minimum"] == 0
    assert split["test_ratio"]["default"] == 0.2
    transformer = schema["$defs"]["models"]["Transformer"]["properties"]
    assert transformer["activation"]["enum"] == ["gelu", "relu"]


def test_cli_shows_fields_with_their_limits_and_prints_the_schema(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    main(arguments=["show", "data/splits", "ClassTimeRatio"])
    shown = capsys.readouterr().out
    assert "test_ratio: float = 0.2  (must be in (0, 1))" in shown
    assert "ignore_folds: bool = False\n" in shown
    main(arguments=["schema", "--out", str(tmp_path / "schema.json")])
    written = json.loads((tmp_path / "schema.json").read_text())
    assert written == json.loads(json.dumps(build()))
