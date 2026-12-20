import pytest
import torch

from kairots.metrics.CrossEntropy import CrossEntropy
from kairots.models.CfC import CfC
from kairots.scalers.MinMax import MinMax
from kairots.schedulers.Exponential import Exponential


def _panel() -> torch.Tensor:
    torch.manual_seed(7)
    batch_x = torch.randn(3, 8, 4)
    batch_x[:, :, 1:][torch.rand(3, 8, 3) < 0.5] = torch.nan
    batch_x[:, :, 0] = torch.arange(8, dtype=batch_x.dtype)
    return batch_x


def _model(*, cell: str = "CfC") -> CfC:
    torch.manual_seed(11)
    config = CfC.Config(input_length=8, input_channels=4, cell=cell, hidden=6)  # pyright: ignore[reportArgumentType]
    return CfC(config=config).eval()


@pytest.mark.parametrize("cell", ["CfC", "noGate", "CfS", "mmRNN"])
def test_every_cell_ignores_padding_and_reads_time(*, cell: str) -> None:
    batch_x = _panel()
    model = _model(cell=cell)
    logits = model(batch_x=batch_x)
    padded = torch.cat((batch_x, torch.full((3, 5, 4), torch.nan)), dim=1)
    spread = batch_x.clone()
    spread[:, :, 0] *= 10
    assert logits.shape == (3, 2) and torch.isfinite(logits).all()
    assert torch.allclose(logits, model(batch_x=padded))
    assert not torch.allclose(logits, model(batch_x=spread))


def test_cells_have_their_heads() -> None:
    assert not hasattr(_model(cell="CfS"), "time_a")
    assert hasattr(_model(cell="mmRNN"), "lstm_input")
    with pytest.raises(ValueError, match="cell"):
        CfC.Config(cell="LTC")  # pyright: ignore[reportArgumentType]


def test_weighted_cross_entropy_matches_torch() -> None:
    torch.manual_seed(3)
    prediction, target = torch.randn(6, 2), torch.tensor([0, 1, 0, 0, 1, 0])
    metric = CrossEntropy(config=CrossEntropy.Config(class_weights=(1.0, 11.69)))
    metric.update(prediction=prediction[:4], target=target[:4])
    metric.update(prediction=prediction[4:], target=target[4:])
    expected = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 11.69]))
    assert metric.compute() == pytest.approx(expected(prediction, target).item())
    assert metric(prediction=prediction, target=target).item() == pytest.approx(
        expected(prediction, target).item()
    )


def test_min_max_scales_observed_values_to_unit_range() -> None:
    nan = float("nan")
    values = torch.tensor([[1.0, nan, 5.0], [3.0, nan, 5.0], [nan, nan, 5.0]])
    scaler = MinMax.fit(values=values, config=MinMax.Config(imputation="masked"))
    assert scaler.mean.tolist() == [1.0, 0.0, 5.0]
    assert scaler.scale.tolist() == [2.0, 1.0, 1.0]


def test_exponential_multiplies_the_rate_every_step() -> None:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = Exponential(config=Exponential.Config(factor=0.9)).build(
        optimizer=optimizer, iterations=3
    )
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.9**3)
