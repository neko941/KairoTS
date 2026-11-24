"""Irregular kind: samples observed at their own, uneven times.

A panel whose rows are a sample's observation times, not a shared grid.
The first channel is `time`, the observation time of the row.
The other channels are NaN where that variable was not observed, so the mask is `~isnan`.
A sample with fewer than `input_length` observation times is padded.
Its rows are NaN in every channel, including `time`.
Models must read the mask (GRUD does); one that does not sees NaN."""

from dataclasses import dataclass

from kairots.data.kinds.Panel import Panel


@dataclass(kw_only=True)
class Irregular(Panel):
    ABSTRACT = True
    REQUIRES = {"data.scaler.imputation": ("masked",)}
