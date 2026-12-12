"""Roll the selected submodel through the global model over rounds.

Title: FedRolex: Model-Heterogeneous Federated Learning with Rolling Sub-Model Extraction
Authors: Alam et al.
Venue: Conference on Neural Information Processing Systems, 2022
DOI: 10.52202/068431-2152
Preprint: arXiv:2212.01548v2
Code: https://github.com/AIoT-MLSys-Lab/FedRolex/tree/813510997e1802eb756d53baa4229c90ce5ac008
ID: 1636
Family: Heterogeneous > PartialTraining > Sliced
Tasks: Classification, Language modeling
OpenReview: https://openreview.net/forum?id=OtxyysUdBE

FedRolex: rolling sub-model extraction, Alam, Liu, Yan and Zhang, NeurIPS 2022 (arXiv:2212.01548v2).

Each round a client trains the global architecture at a model rate, as in the `Sliced` family and HeteroFL.
The kept positions of every shrunk width are a window starting at j mod K and wrapping around (Eq. 2), so every position is trained in turn.
`overlap` r is the appendix ablation: the window advances 1 + floor(rate * (1 - r) * K) positions a round; r = 1 (one position) is FedRolex.
The server takes the unweighted per-element mean over holders (Sec. 3.2), and the Scaler is on, as in the paper's PreResNet18 (Sec. 4).
Defaults follow the paper: rates 1 to 1/16, uniform proportions, Dynamic assignment and 10% participation.

Static batch normalization (`static_norm`) is the paper's (Sec. 4, with the Scaler).
The paper names no label mask; the official code turns it on (config.yml `mask` 1), so `mask` is on.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from kairots.strategies.HeteroFL import HeteroFL
from kairots.strategies.Sliced import Sliced


class FedRolex(Sliced):
    GROUP = "Federated"
    MODELS = HeteroFL.MODELS

    @dataclass(kw_only=True)
    class Config(Sliced.Config):
        name: str = "FedRolex"
        overlap: float = 1.0
        join_ratio: float = 0.1

        def __post_init__(self) -> None:
            super().__post_init__()
            if not 0 <= self.overlap <= 1:
                raise ValueError("overlap lies in [0, 1]")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FedRolex.Config = config
        self.current_iteration = 0

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        self.current_iteration = current_iteration
        return super().select_clients(
            client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """`keep` positions from round * step mod `width`, wrapping around (Eq. 2)."""
        rate = self.rates[client_id]
        step = 1 + int(rate * (1 - self.config.overlap) * width)
        start = self.current_iteration * step % width
        return torch.sort((start + torch.arange(keep)) % width).values
