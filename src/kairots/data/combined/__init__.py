"""Lazy discovery of `data.source.combine` settings, which reshape or join datasets."""

from kairots.registry import surface

get, names, __getattr__, __dir__ = surface(package=__name__)

__all__ = ["get", "names"]
