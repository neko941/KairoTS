"""Panel kind: equal-length labeled multivariate sequences (classification data).

Each sample is its own sequence of `input_length` steps with one class label.
Client frames have one row per (sample, step), sorted by both.
Columns include `sample`, `step`, and `fold`.
The `fold` is the archive's official "train"/"test".
The `label` is an index into the manifest's shared `classes` vocabulary.
The remaining columns are the channel columns."""

from dataclasses import dataclass

from kairots.data.kinds.base import Source


@dataclass(kw_only=True)
class Panel(Source):
    ABSTRACT = True

    @dataclass(kw_only=True)
    class Config(Source.Config):
        input_length: int = 0
        num_classes: int = 0
