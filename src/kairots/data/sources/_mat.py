"""MATLAB v5-family file reading for the neuro data sources.

Classic `.mat` files (MATLAB 5.0 to 7.2) are read with `scipy.io.loadmat`, which ships in the `signal` extra.
A v7.3 file is HDF5 and is refused here with a clear message instead of a scipy error."""

from pathlib import Path


def load_mat(*, path: Path) -> dict:
    """The variables of a classic `.mat` file, structs as objects."""
    with path.open("rb") as handle:
        head = handle.read(128)
    if head.startswith(b"MATLAB 7.3"):
        raise ValueError(f"{path.name}: MATLAB v7.3 (HDF5) needs the HDF5 reader")
    if not head.startswith(b"MATLAB"):
        raise ValueError(f"{path.name}: not a MATLAB .mat file")
    try:
        from scipy.io import loadmat
    except ImportError as error:
        raise ImportError(
            f"{path.name} is read with scipy: pip install kairots[signal]"
        ) from error
    return loadmat(path, struct_as_record=False, squeeze_me=True)
