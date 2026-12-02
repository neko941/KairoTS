import polars as pl
import pytest
import torch

from kairots.data.splits.Predefined import Predefined
from kairots.evaluation.Calibrated import Calibrated
from kairots.evaluation.WindowCalibrated import WindowCalibrated
from kairots.registry import get


def test_scores_and_labels_are_per_window(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two windows of three steps, flattened in window order as Calibrated returns them.
    steps = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 6.0])
    labels = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    total = torch.tensor(5.0)
    monkeypatch.setattr(
        Calibrated, "_scores", lambda self, **_: (steps, labels, total, total)
    )
    evaluation = WindowCalibrated(config=WindowCalibrated.Config(), loss_function=None)
    scores, window_labels, loss_sum, count = evaluation._scores(
        model=torch.nn.Identity(),
        values=torch.zeros(0),
        windows=[(0, 3), (3, 6)],
        experiment=None,
        view=None,
        task=None,
        device=torch.device("cpu"),
    )
    assert scores.tolist() == [2.0, 2.0]
    assert window_labels.tolist() == [0.0, 1.0]
    assert loss_sum is total and count is total
    assert get(category="evaluation", name="WindowCalibrated") is WindowCalibrated


def test_test_windows_step_by_test_stride() -> None:
    frame = pl.DataFrame({"fold": ["train"] * 4 + ["test"] * 6})
    tiled = Predefined().series(
        frame=frame, input_length=3, output_length=0, offset_length=0
    )
    strided = Predefined(config=Predefined.Config(test_stride=1)).series(
        frame=frame, input_length=3, output_length=0, offset_length=0
    )
    assert [start for start, _ in tiled["test"]] == [4, 7]
    assert [start for start, _ in strided["test"]] == [4, 5, 6, 7]
