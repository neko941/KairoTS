"""Select a random submodel of fixed width for each participating client.

Title: Expanding the Reach of Federated Learning by Reducing Client Resource Requirements
Authors: Caldas et al.
Venue: preprint
DOI: none
Preprint: arXiv:1812.07210v2
Code: none
ID: 1369
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification
OpenReview: https://openreview.net/forum?id=SJlpM3RqKQ

Each selected client trains a sub-model keeping a fixed fraction of every hidden width (Sec. 3.2, Figure 2), drawn at random every round.
The fraction is the federated dropout rate, `model_rates`; the paper finds 0.75 works across the board (Sec. 4.3).
Input and output layers stay whole, as the paper keeps the input and logits layers.
Each feed-forward hidden width and per-head width is drawn per layer; d_model, the residual stream, has one draw for every layer.
Attention keeps its heads and drops positions of the per-head width; the paper covers only dense and convolutional layers.
The paper leaves the averaging of partly held elements open: the server takes the unweighted mean over holders, as `Sliced` does.
No rescaling, statistics query or label masking is described, so the Scaler, `static_norm` and `mask` are off.
The FedRolex official code runs it with static batch normalization and the label mask, as HeteroFL: set both for that comparison.

Not implemented: the lossy downlink compression of Sec. 3.1 (basis transform, subsampling and quantization).
"""

import random
from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.strategies.Sliced import Sliced


class FederatedDropout(Sliced):
    GROUP = "Federated"
    # Every model with d_model and d_ff whose layer names say its layout (conventions.md, Layer names).
    MODELS = (
        "Autoformer",
        "CNN",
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
    class Config(Sliced.Config):
        name: str = "FederatedDropout"
        model_rates: tuple[float, ...] = (0.75,)
        scale: bool = False
        static_norm: bool = False
        mask: bool = False
        join_ratio: float = 0.1

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """`keep` positions drawn uniformly without replacement, fixed by round, client and field."""
        draw = random.Random(f"{self.draw_seed}:{client_id}:{field}")
        return torch.tensor(sorted(draw.sample(range(width), keep)))
