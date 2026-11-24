"""Spatio-temporal kind: sensor networks recorded over time.

Each network is one long frame with `date`, an integer `node`, and the feature channels.
`manifest_fields` carries `num_nodes` and the road `graph` as `[from, to, cost]` edges.
Select clients with `PerNode`."""

from dataclasses import dataclass

from kairots.data.kinds.base import Source


@dataclass(kw_only=True)
class SpatioTemporal(Source):
    ABSTRACT = True
