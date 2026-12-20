"""The `Model` base class every model extends, the `Sliceable` family marker, the shared `PassThrough` head, and settings shared by several models.

Diffusion settings carry method-specific profile overrides."""

import re
from dataclasses import dataclass
from typing import Annotated, Any

from torch import Tensor, nn

from kairots.limits import Range

HEAD_METHODS = {
    "forecasting": "Forecasting",
    "classification": "Classification",
    "quantile": "Quantile",
    "gaussian": "Gaussian",
    "imputation": "Imputation",
    "samples": "Samples",
    "control": "Control",
    "generation": "Generation",
}


def renamed(*, model_type: Any, state: dict[str, Any]) -> dict[str, Any]:
    """A checkpoint of an earlier version under the model's current parameter names.

    `RENAMED` lists (pattern, replacement) pairs applied in order to every key; see conventions.md, Layer names."""
    pairs = getattr(model_type, "RENAMED", ())
    if not pairs:
        return state
    migrated = {}
    for key, value in state.items():
        for pattern, replacement in pairs:
            key = re.sub(pattern, replacement, key)
        migrated[key] = value
    return migrated


class Model(nn.Module):
    def __init__(self, *, config: Any) -> None:
        super().__init__()
        implemented = self.heads()
        selected = getattr(config, "head", None)
        if selected not in implemented:
            raise ValueError(
                f"{type(self).__name__} head must be one of "
                f"{sorted(implemented)}, got {selected!r}"
            )
        self.config = config
        self._head_method = next(
            method for method, name in HEAD_METHODS.items() if name == selected
        )

    @classmethod
    def heads(cls) -> set[str]:
        return {
            name
            for method, name in HEAD_METHODS.items()
            if callable(getattr(cls, method, None))
        }

    def forward(self, **arguments: Any) -> Any:
        return getattr(self, self._head_method)(**arguments)


class Sliceable:
    """A model whose widths the `Sliced` strategies cut (HeteroFL, FederatedDropout, FedRolex, FjORD, eFD).

    Its layer names follow conventions.md, Layer names, so a strategy reads every width from a parameter path.
    A strategy lists `Sliceable` in `MODELS` and accepts every model that inherits it.
    It adds no parameters, methods or settings, so state keys and results do not change."""


class PassThrough(nn.Module):
    """A head without parameters, for a task whose body output is already the answer."""

    def __init__(self, *, config: Any) -> None:
        super().__init__()

    @staticmethod
    def body_length(*, config: Any) -> int:
        return config.output_length

    def forward(self, *, features: Tensor) -> Tensor:
        return features


class Diffusion:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Diffusion"
        diffusion_steps: Annotated[int, Range(low=1)] = 1000
        beta_start: float = 1e-4
        beta_end: float = 0.02


class ConditionalDiffusion:
    @dataclass(kw_only=True)
    class Config(Diffusion.Config):
        name: str = "ConditionalDiffusion"
        samples: Annotated[int, Range(low=1)] = 100


class FeatureWidth:
    @dataclass(kw_only=True)
    class Config:
        name: str = "FeatureWidth"
        width: Annotated[int, Range(low=1)] = 64


class ResidualStack:
    @dataclass(kw_only=True)
    class Config(FeatureWidth.Config):
        name: str = "ResidualStack"
        layers: Annotated[int, Range(low=1)] = 4


class HiddenWidth:
    @dataclass(kw_only=True)
    class Config:
        name: str = "HiddenWidth"
        hidden: Annotated[int, Range(low=1)] = 64


class Dropout:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Dropout"
        dropout: Annotated[float, Range(low=0, high=1, high_open=True)] = 0.1


class EmbeddingDimensions:
    @dataclass(kw_only=True)
    class Config:
        """Vaswani et al.: d_model embedding width and d_ff intermediate width."""

        name: str = "EmbeddingDimensions"
        d_model: Annotated[int, Range(low=1)] = 16
        d_ff: Annotated[int, Range(low=1)] = 32


class EncoderDepth:
    @dataclass(kw_only=True)
    class Config:
        name: str = "EncoderDepth"
        encoder_layers: Annotated[int, Range(low=1)] = 2
