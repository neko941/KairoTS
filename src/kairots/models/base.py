"""The `Model` base class every model extends, the shared `PassThrough` head, and settings shared by several models.

Diffusion settings carry method-specific profile overrides."""

from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn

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
        diffusion_steps: int = 1000
        beta_start: float = 1e-4
        beta_end: float = 0.02


class ConditionalDiffusion:
    @dataclass(kw_only=True)
    class Config(Diffusion.Config):
        name: str = "ConditionalDiffusion"
        samples: int = 100


class FeatureWidth:
    @dataclass(kw_only=True)
    class Config:
        name: str = "FeatureWidth"
        width: int = 64


class ResidualStack:
    @dataclass(kw_only=True)
    class Config(FeatureWidth.Config):
        name: str = "ResidualStack"
        layers: int = 4


class HiddenWidth:
    @dataclass(kw_only=True)
    class Config:
        name: str = "HiddenWidth"
        hidden: int = 64


class Dropout:
    @dataclass(kw_only=True)
    class Config:
        name: str = "Dropout"
        dropout: float = 0.1


class EmbeddingDimensions:
    @dataclass(kw_only=True)
    class Config:
        """Vaswani et al.: d_model embedding width and d_ff intermediate width."""

        name: str = "EmbeddingDimensions"
        d_model: int = 16
        d_ff: int = 32


class EncoderDepth:
    @dataclass(kw_only=True)
    class Config:
        name: str = "EncoderDepth"
        encoder_layers: int = 2
