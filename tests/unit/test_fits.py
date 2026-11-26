import pytest
import torch

from kairots.models.FITS import FITS


@pytest.mark.parametrize(
    ("context", "output", "harmonic", "complex_parameters"),
    # Paper Tab. 5 (ETTh1/ETTh2, one shared layer).
    [(360, 96, 2, 2279), (720, 720, 6, 77224), (90, 336, 4, 3321)],
)
def test_parameter_count_matches_paper(
    context: int, output: int, harmonic: int, complex_parameters: int
) -> None:
    config = FITS.Config(input_length=context, output_length=output, harmonic=harmonic)
    model = FITS(config=config)
    assert sum(p.numel() for p in model.parameters()) == 2 * complex_parameters


def test_backcast_supervises_whole_window() -> None:
    model = FITS(config=FITS.Config(input_length=48, output_length=12, backcast=True))
    batch_x, batch_y = torch.randn(4, 48, 7), torch.randn(4, 12, 7)
    model.train()
    assert model(batch_x=batch_x).shape == (4, 60, 7)
    assert model.supervision(batch_x=batch_x, batch_y=batch_y).shape == (4, 60, 7)
    model.eval()
    assert model(batch_x=batch_x).shape == (4, 12, 7)
    assert model.supervision(batch_x=batch_x, batch_y=batch_y) is batch_y


@pytest.mark.parametrize("individual", [False, True])
def test_learns_a_periodic_series(individual: bool) -> None:
    torch.manual_seed(0)
    time = torch.arange(2000, dtype=torch.float32)
    series = torch.stack([torch.sin(2 * torch.pi * time / 24 + k) for k in range(3)], 1)
    windows = series.unfold(0, 120, 1).permute(0, 2, 1)
    batch_x, batch_y = windows[:, :96], windows[:, 96:]
    config = FITS.Config(
        input_length=96, output_length=24, input_channels=3, individual=individual
    )
    model = FITS(config=config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(200):
        optimizer.zero_grad()
        loss = (model(batch_x=batch_x) - batch_y).square().mean()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-3


def test_gradient_learner_trains_on_the_backcast_target() -> None:
    from kairots.learners.Gradient import Gradient

    model = FITS(config=FITS.Config(input_length=48, output_length=12, backcast=True))
    learner = Gradient(config=Gradient.Config())
    batches = [(torch.randn(4, 48, 7), torch.randn(4, 12, 7))]
    loss = learner.fit_epoch(
        model=model,
        optimizer=torch.optim.Adam(model.parameters()),
        batches=batches,
        device=torch.device("cpu"),
        loss_function=lambda *, prediction, target: (
            (prediction - target).square().mean()
        ),
        regularizer=lambda: 0.0,
    )
    assert loss > 0
