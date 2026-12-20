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
    loss = torch.tensor(float("inf"))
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


@pytest.mark.parametrize("form", ["complex", "real"])
def test_form_matches_official_layers(form: str) -> None:
    torch.manual_seed(0)
    model = FITS(config=FITS.Config(input_length=48, output_length=12, form=form))  # pyright: ignore[reportArgumentType]
    if form == "complex":
        assert not model.weight_imag.any() and not model.bias_imag.any()
        # Give the imaginary parts values so the check covers them.
        torch.nn.init.uniform_(model.weight_imag.data, -0.1, 0.1)
        torch.nn.init.uniform_(model.bias_imag.data, -0.1, 0.1)
    width, kept = model.weight_real.shape[1:]
    real, imag = torch.nn.Linear(kept, width), torch.nn.Linear(kept, width)
    real.weight.data, real.bias.data = model.weight_real[0], model.bias_real[0]
    imag.weight.data, imag.bias.data = model.weight_imag[0], model.bias_imag[0]
    batch_x = torch.randn(3, 48, 7)
    # The official forward (models/FITS.py and models/Real_FITS.py).
    mean = batch_x.mean(1, keepdim=True)
    variance = (batch_x - mean).var(1, keepdim=True) + 1e-5
    spectrum = torch.fft.rfft((batch_x - mean) / variance.sqrt(), dim=1)[:, :kept]
    spectrum = spectrum.transpose(1, 2)
    if form == "real":
        out = torch.complex(
            real(spectrum.real) - imag(spectrum.imag),
            real(spectrum.imag) + imag(spectrum.real),
        )
    else:
        layer = torch.nn.Linear(kept, width).to(torch.cfloat)
        layer.weight.data = torch.complex(model.weight_real[0], model.weight_imag[0])
        layer.bias.data = torch.complex(model.bias_real[0], model.bias_imag[0])
        out = layer(spectrum)
    padded = torch.zeros(3, 31, 7, dtype=torch.cfloat)
    padded[:, :width] = out.transpose(1, 2)
    expected = torch.fft.irfft(padded, dim=1) * 60 / 48 * variance.sqrt() + mean
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(batch_x=batch_x), expected[:, -12:])


def test_unknown_form_is_refused() -> None:
    with pytest.raises(ValueError, match="form"):
        FITS.Config(form="quaternion")  # pyright: ignore[reportArgumentType]


def test_anomaly_detection_reconstructs_from_a_downsampled_window() -> None:
    # The code's AD: window 200, DSR 4, so 50 steps interpolated back to 200.
    config = FITS.Config(
        input_length=200,
        output_length=200,
        input_channels=3,
        cutoff_frequency=10,
        reconstruct=True,
    )
    model = FITS(config=config)
    assert model.weight_real.shape == (1, 40, 10)
    window = torch.randn(2, 200, 3)
    changed = window.clone()
    changed[:, 1::4] += 5.0  # steps the downsampled copy never sees
    assert model(batch_x=window).shape == (2, 200, 3)
    torch.testing.assert_close(model(batch_x=window), model(batch_x=changed))


def test_anomaly_detection_needs_a_dividing_rate() -> None:
    with pytest.raises(ValueError, match="divide"):
        FITS.Config(input_length=202, output_length=202, reconstruct=True)
