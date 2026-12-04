"""Predict masked patches from the remaining time-series context.

Title: A Time Series is Worth 64 Words: Long-term Forecasting with Transformers
Authors: Nie et al.
Venue: International Conference on Learning Representations, 2023
DOI: none
Preprint: arXiv:2211.14730v2
Code: https://github.com/yuqinie98/PatchTST/tree/204c21efe0b39603ad6e2ca640ef5896646ab1a9
ID: 242
Family: Task > Self-supervised learning
Tasks: Forecasting

The split gives forecasting windows; only the input window is used.
`prepare` follows the official pre-training callbacks:

- `revin` normalizes each window and channel by its mean and standard deviation (RevIN without affine, eps 1e-5, not undone);
- the window is cut into N = (L - P) // S + 1 patches of `patch_length` P with `stride` S, dropping the first L - (P + S(N - 1)) steps;
- per sample and channel, `int(N (1 - mask_ratio))` patches chosen uniformly at random are kept and the rest are set to 0.

The model input is the masked patches laid end to end, [batch, N P, channels].
The target is the unmasked patches in the same layout, NaN at kept patches.
The NaN-aware MSE is then the official loss: the squared error over masked patches only.
The model's `patch_length` and `stride` must match the task's.

Training masks continue the job's generator.
Scoring masks restart from `seed` for every client and evaluation.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class MaskedPatches:
    GROUP = "Imputation"
    HEAD = "Imputation"
    RECONSTRUCTS = False
    LOSS = "MSE"
    METRICS = ("MSE",)

    @dataclass(kw_only=True)
    class Config:
        name: str = "MaskedPatches"
        patch_length: int = 12
        stride: int = 12
        mask_ratio: float = 0.4
        revin: bool = True
        seed: int = 0

        def __post_init__(self) -> None:
            if min(self.patch_length, self.stride) < 1:
                raise ValueError(
                    "MaskedPatches patch_length and stride must be positive"
                )
            if not 0.0 < self.mask_ratio < 1.0:
                raise ValueError("MaskedPatches mask_ratio must be in (0, 1)")

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def prepare(
        self,
        *,
        batch_x: Tensor,
        batch_y: Tensor,
        output_length: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        if generator is None:
            raise ValueError("MaskedPatches needs a generator to draw masks")
        config = self.config
        values = batch_x
        if config.revin:
            mean = values.mean(dim=1, keepdim=True)
            deviation = torch.sqrt(
                values.var(dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            values = (values - mean) / deviation
        length = values.shape[1]
        count = (
            max(length, config.patch_length) - config.patch_length
        ) // config.stride + 1
        start = length - (config.patch_length + config.stride * (count - 1))
        patches = values[:, start:].unfold(
            1, config.patch_length, config.stride
        )  # [batch, N, channels, P]
        batch, _, channels, _ = patches.shape
        keep = int(count * (1 - config.mask_ratio))
        noise = torch.rand(batch, count, channels, generator=generator).to(
            values.device
        )
        # Official random_masking: the `keep` patches with the smallest noise stay.
        masked = (noise.argsort(dim=1).argsort(dim=1) >= keep).unsqueeze(-1)
        model_input = patches.masked_fill(masked, 0.0)
        target = patches.masked_fill(~masked, torch.nan)
        return _series(patches=model_input), _series(patches=target)


def _series(*, patches: Tensor) -> Tensor:
    """[batch, N, channels, P] to the patches laid end to end, [batch, N P, channels]."""
    batch, count, channels, length = patches.shape
    return patches.transpose(2, 3).reshape(batch, count * length, channels)
