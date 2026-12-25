"""Restricted unpickling for dataset files that ship as Python pickles.

Loading a pickle can run code, so only plain containers and NumPy arrays pass.
Any other global is refused by name before it can be called.
"""

import io
import pickle
from pathlib import Path
from typing import Any

_ALLOWED = frozenset(
    {
        ("_codecs", "encode"),
        ("builtins", "frozenset"),
        ("builtins", "set"),
        ("collections", "OrderedDict"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
    }
)


class _Restricted(pickle.Unpickler):
    def find_class(  # positional: pickle.Unpickler signature.
        self, module: str, name: str
    ) -> Any:
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        if module == "numpy.dtypes" and name.endswith("DType"):
            return super().find_class(module, name)
        raise ValueError(f"refused pickle global {module}.{name}")


def load_restricted_pickle(*, path: Path) -> Any:
    """Load one pickle holding plain containers and NumPy arrays only.

    The latin-1 encoding reads Python 2 string keys as text.
    """
    return _Restricted(io.BytesIO(path.read_bytes()), encoding="latin1").load()
