"""Penalize local model drift from the shared parameters.

Title: Federated Optimization in Heterogeneous Networks
Authors: Li et al.
Venue: Conference on Machine Learning and Systems, 2020
DOI: none
Preprint: arXiv:1812.06127v5
Code: none
ID: 7767
Family: Proximal, Traditional
Tasks: Classification, Language modeling
Published: https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html
"""

from dataclasses import dataclass

from kairots.strategies.Proximal import Proximal
from kairots.strategies.Traditional import Traditional


class FedProx(Proximal, Traditional):
    GROUP = "Federated"

    @dataclass(kw_only=True)
    class Config(Proximal.Config, Traditional.Config):
        name: str = "FedProx"
