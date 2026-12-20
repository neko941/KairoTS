"""Options shared by local and remote executor profiles."""

from dataclasses import dataclass
from typing import Annotated

from kairots.limits import Range, check


class Executor:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Executor"
        device: str = "auto"
        num_workers: Annotated[int, Range(low=1)] = 2
        num_gpus: Annotated[float, Range(low=0, finite=True)] = 0.0
        deterministic: bool = True
        seed: int = 941
        runs_dir: str = "runs"
        save_checkpoints: bool = True
        # Resume from this run's checkpoints/resume.pt.
        resume: str = ""

        def __post_init__(self) -> None:
            if not isinstance(self.device, str) or self.device not in (
                "auto",
                "cpu",
                "cuda",
                "mps",
                "multi_cuda",
            ):
                raise ValueError(
                    "runtime.device must be 'auto', 'cpu', 'cuda', 'mps', or 'multi_cuda'"
                )
            check(self)
            if isinstance(self.num_workers, bool) or not isinstance(
                self.num_workers, int
            ):
                raise ValueError("runtime.num_workers must be >= 1")
            if isinstance(self.num_gpus, bool) or not isinstance(
                self.num_gpus, (int, float)
            ):
                raise ValueError("runtime.num_gpus must be finite and >= 0")
