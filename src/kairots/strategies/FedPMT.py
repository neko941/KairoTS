"""Train a depth-dependent subset of model parameters on each client.

Title: Straggler-resilient Federated Learning: Tackling Computation Heterogeneity with Layer-wise Partial Model Training in Mobile Edge Network
Authors: Wu et al.
Venue: preprint
DOI: none
Preprint: arXiv:2311.10002v1
Code: none
ID: 5576
Family: Heterogeneous > PartialTraining > Masked
Tasks: Classification

See Section III and Algorithm 1 of the referenced FedPMT paper.
This framework assigns depths by client index.
Every client trains a suffix of the model's parameter groups with a full forward pass.
Client `k` trains the last `depths[k % len(depths)]` groups (default: depths 1, ..., L).
"""

from dataclasses import dataclass

from kairots.strategies.Masked import Masked


class FedPMT(Masked):
    GROUP = "Federated"

    @dataclass(kw_only=True)
    class Config(Masked.Config):
        name: str = "FedPMT"
        depths: tuple[int, ...] = ()

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def trainable(self, *, client_id: int, groups: list[str]) -> list[str]:
        depths = self.config.depths or tuple(range(1, len(groups) + 1))
        if any(depth < 1 or depth > len(groups) for depth in depths):
            raise ValueError(f"FedPMT depths must lie in [1, {len(groups)}]")
        return groups[-depths[client_id % len(depths)] :]
