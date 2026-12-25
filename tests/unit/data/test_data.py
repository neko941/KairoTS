from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from kairots.data.splits.CompleteWindowRatio import CompleteWindowRatio


def _frame(*, count: int, gap: int | None = None) -> pl.DataFrame:
    dates = [
        index for index in range(count + (1 if gap is not None else 0)) if index != gap
    ]
    return pl.DataFrame({"date": dates, "v": np.arange(len(dates), dtype=np.float32)})


def test_shared_calendar_has_one_cut_for_all_clients() -> None:
    frames = [_frame(count=80), _frame(count=90)]
    cuts = CompleteWindowRatio().shared_cut_dates(
        frames=frames,
        input_length=5,
        output_length=1,
        offset_length=0,
        ratios=(0.6, 0.2, 0.2),
        channels=("v",),
    )
    assert all(cut in frame["date"].to_list() for cut in cuts for frame in frames)


@pytest.mark.parametrize("algorithm", ["sha256", "md5"])
def test_fetch_is_atomic_and_checks_digest(tmp_path: Path, algorithm: str) -> None:
    import hashlib

    from kairots.data._download import RemoteFile, fetch
    from kairots.data.stores.Parquet import ranges

    payload = b"date,OT\n" * 1000
    source = tmp_path / "remote.csv"
    source.write_bytes(payload)
    missing = (tmp_path / "nowhere.csv").as_uri()
    digest = hashlib.new(algorithm, payload, usedforsecurity=False).hexdigest()
    with pytest.raises(ValueError, match=algorithm):
        fetch(
            remote=RemoteFile(
                path="bad.csv",
                urls=(source.as_uri(),),
                **{algorithm: "0" * len(digest)},
            ),
            root=tmp_path / "raw",
        )
    assert list((tmp_path / "raw").iterdir()) == []
    # A half-written .part resumes, and a dead mirror falls through to the next one.
    (tmp_path / "raw" / ".good.csv.part").write_bytes(payload[:100])
    good = fetch(
        remote=RemoteFile(
            path="good.csv", urls=(missing, source.as_uri()), **{algorithm: digest}
        ),
        root=tmp_path / "raw",
    )
    assert good.read_bytes() == payload
    assert sorted(path.name for path in (tmp_path / "raw").iterdir()) == ["good.csv"]
    assert ranges(starts=[1, 2, 3, 7, 8, 10]) == [[1, 3], [7, 8], [10, 10]]


def test_publish_retries_a_transient_rename_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from kairots.data.stores.Parquet import _publish

    build = tmp_path / ".data-1234"
    build.mkdir()
    (build / "manifest.json").write_text("{}", encoding="utf-8")
    target = tmp_path / "data"
    real_replace = os.replace
    calls = []

    def flaky_replace(source: Path, destination: Path) -> None:
        calls.append(source)
        if len(calls) < 3:
            raise PermissionError(5, "Access is denied", str(source))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", flaky_replace)
    _publish(build=build, target=target)
    assert len(calls) == 3
    assert (target / "manifest.json").is_file()
    assert not build.exists()


def test_panel_view_returns_sequence_targets_for_reconstruction() -> None:
    from kairots.data.views.Offline import Offline

    values = torch.arange(24.0).reshape(2, 4, 3)
    batches = list(
        Offline(config=Offline.Config()).batches(
            values=values,
            windows=[(0, 0), (1, 0)],
            input_length=0,
            output_length=4,
            offset_length=0,
            batch_size=2,
            shuffle=False,
            generator=torch.Generator().manual_seed(0),
        )
    )
    batch_x, batch_y = batches[0]
    assert torch.equal(batch_x, values)
    assert torch.equal(batch_y, values)


def test_store_code_digest_follows_the_defining_source_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import sys

    from kairots.data.stores.Parquet import code

    def load(*, text: str) -> type:
        path = tmp_path / "stub_source.py"
        path.write_text(text, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("stub_source", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "stub_source", module)
        spec.loader.exec_module(module)
        return module.Stub

    first = code(types=(load(text="class Stub:\n    VALUE = 1\n"),))
    assert code(types=(load(text="class Stub:\n    VALUE = 1\n"),)) == first
    assert code(types=(load(text="class Stub:\n    VALUE = 2\n"),)) != first
    # A composite source's digest follows its members' files too.
    composite = type(
        "Composite", (), {"MEMBERS": (load(text="class Stub:\n    VALUE = 1\n"),)}
    )
    joined = code(types=(composite,))
    setattr(composite, "MEMBERS", (load(text="class Stub:\n    VALUE = 3\n"),))
    assert code(types=(composite,)) != joined


@pytest.mark.parametrize(("input_length", "output_length"), [(336, 96), (96, 96)])
def test_cut_rows_reproduce_the_ett_loader_windows(
    *, input_length: int, output_length: int
) -> None:
    month = 30 * 24
    borders = {
        "train": (0, 12 * month),
        "validation": (12 * month - input_length, 16 * month),
        "test": (16 * month - input_length, 20 * month),
    }
    # The ETT loaders enumerate every window inside each border pair.
    expected = {
        name: [
            (start, start + input_length)
            for start in range(first, last - input_length - output_length + 1)
        ]
        for name, (first, last) in borders.items()
    }
    # The raw file runs past the last border (ETTh1 has 17420 rows).
    frame = _frame(count=17420).with_columns(pl.col("date").cast(pl.Int64))
    policy = CompleteWindowRatio(
        config=CompleteWindowRatio.Config(cut_rows=(12 * month, 16 * month, 20 * month))
    )
    splits = policy.split(
        frame=frame,
        input_length=input_length,
        output_length=output_length,
        offset_length=0,
        ratios=(0.6, 0.2, 0.2),
        channels=("v",),
        lookback_crosses_boundary=True,
        min_windows=1,
    )
    assert splits == expected


def test_drop_last_drops_only_the_short_training_batch() -> None:
    from kairots.data.views.Offline import Offline

    values = torch.arange(60.0).reshape(30, 2)
    options = {
        "values": values,
        "windows": [(start, start + 2) for start in range(10)],
        "input_length": 2,
        "output_length": 1,
        "offset_length": 0,
        "batch_size": 4,
        "generator": torch.Generator().manual_seed(0),
    }
    view = Offline(config=Offline.Config(drop_last=True))
    assert [len(x) for x, _ in view.batches(**options, shuffle=True)] == [4, 4]
    assert [len(x) for x, _ in view.batches(**options, shuffle=False)] == [4, 4, 2]
    view = Offline(config=Offline.Config(drop_last_evaluation=True))
    assert [len(x) for x, _ in view.batches(**options, shuffle=True)] == [4, 4, 2]
    assert [len(x) for x, _ in view.batches(**options, shuffle=False)] == [4, 4]
    with pytest.raises(ValueError, match="no batch"):
        list(view.batches(**{**options, "batch_size": 16}, shuffle=False))


def test_fetch_restarts_when_range_answer_sends_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io
    import urllib.request

    from kairots.data._download import RemoteFile, fetch

    payload = b"x" * 1000
    root = tmp_path / "raw"
    root.mkdir()
    (root / ".f.bin.part").write_bytes(payload[:100])

    class Lying206(io.BytesIO):
        status = 206
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self) -> "Lying206":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout: Lying206(payload)
    )
    digest = hashlib.sha256(payload).hexdigest()
    good = fetch(
        remote=RemoteFile(
            path="f.bin", urls=("https://example.invalid/f",), sha256=digest
        ),
        root=root,
    )
    assert good.read_bytes() == payload


def test_store_code_digest_follows_shared_readers() -> None:
    from kairots.data.sources import _edf
    from kairots.data.stores.Parquet import _helpers
    from kairots.registry import get

    source_type = get(category="data/sources", name="SleepEDF")
    assert str(_edf.__file__) in _helpers(module=source_type.__module__)
