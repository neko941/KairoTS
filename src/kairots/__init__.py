"""KairoTS: modular time-series learning, with a lightweight import surface."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from kairots.registry import register

if TYPE_CHECKING:
    from kairots.__main__ import main
    from kairots.config.schema import Experiment
    from kairots.runtime.orchestrator import RunResult, evaluate, fit, run

__all__ = ["Experiment", "RunResult", "evaluate", "fit", "main", "register", "run"]
try:
    # The installed package's version, so it never drifts from pyproject.toml.
    __version__ = version("kairots")
except PackageNotFoundError:  # a source tree on sys.path without an install
    __version__ = "unknown"


def __getattr__(name: str) -> Any:  # positional: Python module attribute hook.
    if name == "main":
        from kairots.__main__ import main

        return main
    if name == "Experiment":
        from kairots.config.schema import Experiment

        return Experiment
    if name in {"RunResult", "evaluate", "fit", "run"}:
        from kairots.runtime.orchestrator import RunResult, evaluate, fit, run

        return {
            "RunResult": RunResult,
            "evaluate": evaluate,
            "fit": fit,
            "run": run,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
