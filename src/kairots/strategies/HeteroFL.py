"""HeteroFL: heterogeneous width-shrunk local models, Diao, Ding and Tarokh, ICLR 2021 (arXiv:2010.01264v3).

Each round a client trains the global architecture at a model rate r (Sec. 3, Heterogeneous Models), as in the `Submodel` family.
HeteroFL keeps the first positions of every shrunk width (the upper-left submatrix, Sec. 3).
Attention keeps its heads and shrinks each head, as the official code does (src/fed.py at commit cc40f3e).
The server's unweighted per-element mean is Eqs. 1-3; the Scaler and Fix/Dynamic assignment are Sec. 3 and Sec. 4.
Defaults are the paper's: levels a-e (rates 1 to 1/16), uniform proportions, Dynamic assignment, the Scaler on, and C = 0.1.

Not implemented: static batch normalization's statistics query and Masked CrossEntropy."""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.strategies.Submodel import Submodel


class HeteroFL(Submodel):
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
        name: str = "HeteroFL"
        join_ratio: float = 0.1

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """HeteroFL keeps the first `keep` positions."""
        return torch.arange(keep)
