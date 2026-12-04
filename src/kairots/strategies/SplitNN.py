"""Coordinate split learning across parties that own different input channels.

Title: Split learning for health: Distributed deep learning without sharing raw patient data
Authors: Vepakomma et al.
Venue: preprint
DOI: none
Preprint: arXiv:1812.00564v1
Code: none
ID: 7737
Family: Centralized
Tasks: Classification

Parties share one timeline and own different channels.
There is one client: the aligned table.
Synchronous split learning equals end-to-end training of the block-structured model.
This strategy runs that split learning.
At each training step, every feature party sends its cut-layer activations to the label party.
Each feature party receives the resulting gradients.
Both are billed as the round's uplink.
Parameters never leave their owner, and evaluation-time activations are not billed.
The simulation holds every party's data in one process, so it makes no privacy claim.
"""

from dataclasses import dataclass
from typing import Any

from kairots.runtime.contracts import Message
from kairots.strategies.Centralized import Centralized

FLOAT_BYTES = 4


class SplitNN(Centralized):
    GROUP = "Split"
    MODELS = ("SplitNN",)

    @dataclass(kw_only=True)
    class Config(Centralized.Config):
        name: str = "SplitNN"

    def client_update(self, *, worker: Any, job: Any) -> Any:
        result = super().client_update(worker=worker, job=job)
        model = worker.experiment.model
        # Activations up and gradients down, per window, epoch and feature party.
        cut_bytes = (
            2
            * worker.experiment.learner.epochs
            * result.train_samples
            * len(model.party_channels)
            * model.embedding_dimension
            * FLOAT_BYTES
        )
        result.uplink = Message(
            sender="feature_parties",
            receiver="label_party",
            tensors=result.uplink.tensors,
            encoded_bytes=cut_bytes,
        )
        return result
