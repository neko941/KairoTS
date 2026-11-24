"""Multivariate kind: aligned channels on one regular time grid."""

from dataclasses import dataclass

from kairots.data.kinds.base import Source


@dataclass(kw_only=True)
class Multivariate(Source):
    ABSTRACT = True
