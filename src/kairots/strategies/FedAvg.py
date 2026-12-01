"""Federated Averaging, McMahan et al. (2017).

The server takes the sample-weighted mean of client model parameters, the family default."""

from dataclasses import dataclass

from kairots.strategies.Traditional import Traditional


class FedAvg(Traditional):
    GROUP = "Federated"

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FedAvg"
