"""Components defined outside the package: `register` and installed entry points."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

import kairots
from kairots import registry
from kairots.models.base import Model


@pytest.fixture(autouse=True)
def clean_registry() -> Iterator[None]:
    saved = registry.registered()
    yield
    registry._REGISTERED.clear()
    registry.restore(classes=saved)


def _model(*, name: str = "OutsideModel") -> type:
    class OutsideModel(Model):
        GROUP = "Linear"

        @dataclass(kw_only=True)
        class Config:
            name: str = "OutsideModel"
            head: str = "Forecasting"

        def forecasting(self, *, batch_x: object) -> object:
            return batch_x

    OutsideModel.__name__ = OutsideModel.__qualname__ = name
    return OutsideModel


def test_register_makes_a_class_selectable_like_a_builtin() -> None:
    model = kairots.register(category="models", component=_model())
    assert "OutsideModel" in registry.names(category="models")
    assert "OutsideModel" in registry.names(category="models", task="Forecasting")
    assert "OutsideModel" not in registry.names(
        category="models", task="Classification"
    )
    assert registry.get(category="models", name="OutsideModel") is model
    assert registry.info(category="models", name="OutsideModel")["GROUP"] == "Linear"
    assert registry.module(category="models", name="OutsideModel") == __name__
    assert "OutsideModel" in registry.catalog()["models"]
    from kairots import models

    assert getattr(models, "OutsideModel") is model


def test_register_works_as_a_decorator() -> None:
    @kairots.register(category="metrics")
    class OutsideMetric:
        ROLES = ("metric",)
        TASKS = ("Forecasting",)
        NEEDS = ("point_prediction", "target")
        DIRECTION = "min"

    assert registry.info(category="metrics", name="OutsideMetric")["DIRECTION"] == "min"
    registry.require(
        category="metrics", name="OutsideMetric", task="Forecasting", role="metric"
    )


def test_constants_are_the_class_own_like_a_file() -> None:
    from kairots.strategies.FedRidge import FedRidge

    @kairots.register(category="strategies")
    class OutsideRidge(FedRidge):
        pass

    # A file subclassing FedRidge would not inherit its REQUIRES either.
    assert "REQUIRES" not in registry.info(category="strategies", name="OutsideRidge")


def test_register_rejects_a_builtin_name_and_a_second_class() -> None:
    with pytest.raises(ValueError, match="already exists in kairots.models.Linear"):
        kairots.register(category="models", component=_model(name="Linear"))
    kairots.register(category="models", component=_model())
    # The same class defined again (a re-run script or notebook cell) replaces it.
    kairots.register(category="models", component=_model())

    class OutsideModel:
        pass

    with pytest.raises(ValueError, match="already registered"):
        kairots.register(category="models", component=OutsideModel)
    with pytest.raises(KeyError, match="unknown component category"):
        kairots.register(category="nope", component=OutsideModel)
    with pytest.raises(TypeError, match="needs a class"):
        kairots.register(category="models", component=len)  # type: ignore[arg-type]


def test_unregister_and_restore() -> None:
    model = kairots.register(category="models", component=_model())
    snapshot = registry.registered()
    registry.unregister(category="models", name="OutsideModel")
    assert "OutsideModel" not in registry.names(category="models")
    with pytest.raises(KeyError):
        registry.unregister(category="models", name="OutsideModel")
    registry.restore(classes=snapshot)
    assert registry.get(category="models", name="OutsideModel") is model


def _plugin(*, root: Path, entry_points: str) -> None:
    """An installed distribution: a module and its `.dist-info` with entry points."""
    package = root / "outside_plugin"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "components.py").write_text(
        "import torch\n"
        "from dataclasses import dataclass\n"
        "from kairots.models.base import Model\n"
        "class PluginModel(Model):\n"
        '    GROUP = "MLP"\n'
        "    @dataclass(kw_only=True)\n"
        "    class Config:\n"
        '        name: str = "PluginModel"\n'
        '        head: str = "Forecasting"\n'
        "    def forecasting(self, *, batch_x):\n"
        "        return batch_x\n"
        "class Linear(PluginModel):\n"
        "    pass\n"
    )
    info = root / "outside_plugin-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: outside-plugin\nVersion: 0.1\n"
    )
    (info / "entry_points.txt").write_text(entry_points)


def test_installed_entry_points_are_listed_without_importing(
    workspace_tmp_path: Path,
) -> None:
    _plugin(
        root=workspace_tmp_path,
        entry_points="[kairots.models]\nPluginModel = outside_plugin.components:PluginModel\n",
    )
    script = """
import sys
from kairots.registry import get, info, module, names
assert 'PluginModel' in names(category='models', task='Forecasting')
assert info(category='models', name='PluginModel')['GROUP'] == 'MLP'
assert module(category='models', name='PluginModel') == 'outside_plugin.components'
assert 'outside_plugin.components' not in sys.modules
assert 'torch' not in sys.modules
assert get(category='models', name='PluginModel').__name__ == 'PluginModel'
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=workspace_tmp_path,
        env={"PYTHONPATH": str(workspace_tmp_path), "PATH": ""},
        check=True,
    )


@pytest.mark.parametrize(
    ("entry_points", "message"),
    [
        (
            "[kairots.models]\nOther = outside_plugin.components:PluginModel\n",
            "must name its class the same",
        ),
        (
            "[kairots.models]\nLinear = outside_plugin.components:Linear\n",
            "'Linear' is defined twice",
        ),
        (
            "[kairots.models]\nMissing = outside_plugin.components:Missing\n",
            "defines no top-level class 'Missing'",
        ),
    ],
)
def test_entry_point_mistakes_fail_with_their_name(
    workspace_tmp_path: Path, entry_points: str, message: str
) -> None:
    _plugin(root=workspace_tmp_path, entry_points=entry_points)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from kairots.registry import names; names(category='models')",
        ],
        cwd=workspace_tmp_path,
        env={"PYTHONPATH": str(workspace_tmp_path), "PATH": ""},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert message in result.stderr
