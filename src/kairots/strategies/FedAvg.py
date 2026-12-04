"""Aggregate locally trained models by client sample count.

Title: Communication-Efficient Learning of Deep Networks from Decentralized Data
Authors: McMahan et al.
Venue: International Conference on Artificial Intelligence and Statistics, 2017
DOI: none
Preprint: arXiv:1602.05629v4
Code: none
ID: 7846
Family: Traditional
Tasks: Classification, Language modeling

The server takes the sample-weighted mean of client model parameters, the family default.
"""

from dataclasses import dataclass

from kairots.strategies.Traditional import Traditional


class FedAvg(Traditional):
    GROUP = "Federated"

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FedAvg"
