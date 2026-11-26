"""Per-channel min-max scaler: `(x - min) / (max - min)` over the fitting rows.

Statistics skip missing values (with `imputation="masked"`).
A constant or unobserved channel keeps scale 1; an unobserved one keeps min 0."""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.scalers.Standard import Standard


@dataclass(kw_only=True)
class MinMax(Standard):
    @dataclass(kw_only=True)
    class Config(Standard.Config):
        name: str = "MinMax"

    @classmethod
    def fit(cls, *, values: Tensor, config: Standard.Config) -> MinMax:
        if config.fit_rows:
            values = values[: config.fit_rows]
        if config.imputation is None and values.isnan().any():
            raise ValueError("missing values require data.scaler.imputation='masked'")
        missing = values.isnan()
        low = values.masked_fill(missing, torch.inf).amin(dim=0)
        high = values.masked_fill(missing, -torch.inf).amax(dim=0)
        unobserved = missing.all(dim=0)
        low = torch.where(unobserved, torch.zeros_like(low), low)
        scale = torch.where(unobserved, torch.ones_like(low), high - low)
        constant = scale < 10 * torch.finfo(scale.dtype).eps
        return cls(mean=low, scale=torch.where(constant, torch.ones_like(scale), scale))
