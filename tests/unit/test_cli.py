"""The command line explains mistakes and previews runs."""

import json
from pathlib import Path
from typing import Any

import pytest

from kairots.__main__ import main
from kairots.registry import suggest


def _config(*, directory: Path, **values: Any) -> str:
    path = directory / "config.json"
    path.write_text(
        json.dumps(
            {
                "data": {"source": {"name": "ETDataset"}},
                "model": {"name": "DLinear"},
                "runtime": {"name": "Serial", "runs_dir": str(directory / "runs")},
                **values,
            }
        )
    )
    return str(path)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--model.name", "PatchTTS"), "did you mean PatchTST"),
        (("--model.moving_averge", "3"), "did you mean moving_average_kernel"),
        (("--modle.name", "DLinear"), "did you mean model"),
        (("--run", "missing"), "unknown run"),
    ],
)
def test_mistakes_are_explained_without_a_traceback(
    extra: tuple[str, ...],
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(arguments=["--config", _config(directory=tmp_path), *extra])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


def test_missing_config_file_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(arguments=["--config", "missing.json"])
    assert "missing.json" in capsys.readouterr().err


def test_dry_run_prints_every_run_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _config(directory=tmp_path, seeds=[1, 2])
    main(arguments=["--config", path, "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == ["seed1", "seed2"]
    assert "DLinear on ETDataset" in lines[0]
    assert not (tmp_path / "runs").exists()


def test_show_finds_the_category_itself(capsys: pytest.CaptureFixture[str]) -> None:
    main(arguments=["show", "DLinear"])
    assert capsys.readouterr().out.startswith("models DLinear\n")
    with pytest.raises(SystemExit):
        main(arguments=["show", "Dlinaer"])
    assert "did you mean DLinear" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(arguments=["list", "model"])
    assert "did you mean models" in capsys.readouterr().err


def test_reasoning_config_names_its_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "reasoning.json"
    path.write_text(json.dumps({"reasoning": {}}), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(arguments=["--config", str(path), "--dry-run"])
    assert "kairots reason --config" in capsys.readouterr().err


def test_no_suggestion_when_nothing_is_close() -> None:
    assert suggest(name="zzz", choices=("DLinear", "PatchTST")) == ""
