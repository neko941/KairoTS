"""Decentralized proximal baseline: gossip plus a proximal local objective.

Title: Federated Optimization in Heterogeneous Networks
Authors: Li et al.
Venue: Conference on Machine Learning and Systems, 2020
DOI: none
Preprint: arXiv:1812.06127v5
Code: none
ID: 7767
Family: Proximal, Decentralized
Tasks: Classification, Language modeling
Published: https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html

The proximal penalty follows Li et al., "Federated Optimization in Heterogeneous Networks," MLSys 2020.
The paper is arXiv:1812.06127.
This framework composition anchors the penalty on each client's starting mixed model.
It does not specify a standalone paper benchmark for decentralized FedProx.
"""

from dataclasses import dataclass

from kairots.strategies.Decentralized import Decentralized
from kairots.strategies.Proximal import Proximal


class DFedProx(Proximal, Decentralized):
    GROUP = "Decentralized"

    @dataclass(kw_only=True)
    class Config(Proximal.Config, Decentralized.Config):
        name: str = "DFedProx"
