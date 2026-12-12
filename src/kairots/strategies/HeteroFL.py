"""Train nested submodels at different client widths.

Title: HeteroFL: Computation and Communication Efficient Federated Learning for Heterogeneous Clients
Authors: Diao et al.
Venue: International Conference on Learning Representations, 2021
DOI: none
Preprint: arXiv:2010.01264v3
Code: https://github.com/diaoenmao/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients/tree/cc40f3e46b0fab5364d62a1bb623d3764daf179d
ID: 957
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification, Language modeling
OpenReview: https://openreview.net/forum?id=TNkPBBYFkXg

Each round a client trains the global architecture at a model rate r (Sec. 3, Heterogeneous Models), as in the `Sliced` family.
HeteroFL keeps the first positions of every shrunk width (the upper-left submatrix, Sec. 3).
Attention keeps its heads and shrinks each head, as the official code does (src/fed.py at commit cc40f3e).
The server's unweighted per-element mean is Eqs. 1-3; the Scaler and Fix/Dynamic assignment are Sec. 3 and Sec. 4.
Defaults are the paper's: levels a-e (rates 1 to 1/16), uniform proportions, Dynamic assignment, the Scaler on, and C = 0.1.

Static batch normalization (sBN) and the Masked Cross-Entropy Loss (Sec. 3) are `Sliced.static_norm` and `Sliced.mask`, on by default.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.strategies.Sliced import Sliced


class HeteroFL(Sliced):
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
        name: str = "HeteroFL"
        join_ratio: float = 0.1

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """HeteroFL keeps the first `keep` positions."""
        return torch.arange(keep)
