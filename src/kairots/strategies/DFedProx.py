"""Decentralized proximal baseline: gossip plus a proximal local objective.

The proximal penalty follows Li et al., "Federated Optimization in Heterogeneous Networks," MLSys 2020.
The paper is arXiv:1812.06127.
This framework composition anchors the penalty on each client's starting mixed model.
It does not specify a standalone paper benchmark for decentralized FedProx."""

from dataclasses import dataclass

from kairots.strategies.Decentralized import Decentralized
from kairots.strategies.Proximal import Proximal


class DFedProx(Proximal, Decentralized):
    GROUP = "Decentralized"

    @dataclass(kw_only=True)
    class Config(Proximal.Config, Decentralized.Config):
        name: str = "DFedProx"
