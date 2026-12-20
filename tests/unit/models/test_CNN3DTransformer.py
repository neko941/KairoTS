import pytest
import torch

from kairots.models.CNN3DTransformer import CNN3DTransformer


@pytest.mark.parametrize("architecture", ["serial", "cnn", "transformer", "parallel"])
def test_architectures_give_class_scores(*, architecture: str) -> None:
    model = CNN3DTransformer(config=CNN3DTransformer.Config(architecture=architecture))  # pyright: ignore[reportArgumentType]
    scores = model(batch_x=torch.randn(3, 256, 18))
    assert scores.shape == (3, 2)
    # Table 5's ReLU on the output units.
    assert (scores >= 0).all()


def test_spectrogram_has_33_bins_7_frames_and_unit_channels() -> None:
    model = CNN3DTransformer(config=CNN3DTransformer.Config())
    volume = model.spectrogram(batch_x=torch.randn(2, 256, 18))
    assert volume.shape == (2, 18, 33, 7)
    assert volume.mean(dim=(2, 3)).abs().max() < 1e-5
    assert torch.allclose(volume.std(dim=(2, 3)), torch.ones(2, 18), atol=1e-5)


def test_serial_encoder_sees_one_frame_after_pooling() -> None:
    model = CNN3DTransformer(config=CNN3DTransformer.Config())
    assert model.cnn_encoder is not None
    assert model.cnn_encoder.position.shape == (1, 1, 64)
    assert len(model.cnn_encoder.encoder.layers) == 3


def test_rejects_unknown_architecture() -> None:
    with pytest.raises(ValueError, match="architecture"):
        CNN3DTransformer.Config(architecture="stacked")  # pyright: ignore[reportArgumentType]
