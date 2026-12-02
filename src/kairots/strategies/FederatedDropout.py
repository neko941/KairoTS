"""Federated Dropout: random sub-models of a fixed size, Caldas, Konecny, McMahan and Talwalkar (arXiv:1812.07210v2).

Each selected client trains a sub-model keeping a fixed fraction of every hidden width (Sec. 3.2, Figure 2), drawn at random every round.
The fraction is the federated dropout rate, `model_rates`; the paper finds 0.75 works across the board (Sec. 4.3).
Input and output layers stay whole, as the paper keeps the input and logits layers.
Attention keeps its heads and drops positions of the per-head width; the paper covers only dense and convolutional layers.
The paper leaves the averaging of partly held elements open: the server takes the unweighted mean over holders, as `Submodel` does.
No rescaling is described, so the Scaler is off.

Not implemented: the lossy downlink compression of Sec. 3.1 (basis transform, subsampling and quantization)."""

import random
from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.strategies.Submodel import Submodel


class FederatedDropout(Submodel):
    GROUP = "Federated"
    # Every model with d_model and d_ff whose layer names say its layout (conventions.md, Layer names).
    MODELS = (
        "Autoformer",
        "Informer",
        "PatchTST",
        "PiXTime",
        "TimeMixer",
        "TimesNet",
        "Transformer",
        "iFlashformer",
        "iFlowformer",
        "iInformer",
        "iReformer",
        "iTransformer",
    )

    @dataclass(kw_only=True)
    class Config(Submodel.Config):
        name: str = "FederatedDropout"
        model_rates: tuple[float, ...] = (0.75,)
        scale: bool = False
        join_ratio: float = 0.1

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """`keep` positions drawn uniformly without replacement, fixed by round, client and field."""
        draw = random.Random(f"{self.draw_seed}:{client_id}:{field}")
        return torch.tensor(sorted(draw.sample(range(width), keep)))
