"""Collection kind: univariate series of different lengths, one client per series.

Client frames have an integer `date` (step index) and a `fold`.
The `fold` is the archive's official `train`/`test`.
Frames have one channel column, `value`."""

from dataclasses import dataclass

from kairots.data.kinds.base import Source


@dataclass(kw_only=True)
class Collection(Source):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Config(Source.Config):
        input_channels: tuple[str, ...] = ("value",)
