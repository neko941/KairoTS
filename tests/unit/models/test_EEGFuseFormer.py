"""EEG-FuseFormer (arXiv:2606.02166v2): branch shapes, the Fig. 1 spectrogram layout, the required STFT settings and the 1D-CNN-LSTM L2 group."""

import pytest
import torch

from kairots.models.EEGFuseFormer import EEGFuseFormer

STFT = {"fft_size": 256, "hop_length": 256, "window": "hann"}


@pytest.mark.parametrize("branches", ["fusion", "cnn_lstm", "resnet"])
def test_every_branch_scores_two_classes(branches: str) -> None:
    model = EEGFuseFormer(config=EEGFuseFormer.Config(branches=branches, **STFT))  # pyright: ignore[reportArgumentType]
    model.eval()
    assert model(batch_x=torch.randn(3, 1280, 18)).shape == (3, 2)


def test_spectrogram_concatenates_channels_along_time() -> None:
    model = EEGFuseFormer(config=EEGFuseFormer.Config(**STFT))
    batch_x = torch.zeros(1, 1280, 18)
    batch_x[0, :, 2] = 1.0
    image = model.spectrogram(batch_x=batch_x)
    # Fig. 1: 0-128 Hz rows by 18 channels x 5 one-second frames.
    assert image.shape == (1, 1, 129, 90)
    assert image[..., 10:15].sum() > 0
    assert image[..., :10].sum() == 0 and image[..., 15:].sum() == 0


def test_unstated_stft_fails_loudly() -> None:
    with pytest.raises(ValueError, match="does not state its STFT"):
        EEGFuseFormer.Config()
    EEGFuseFormer.Config(branches="cnn_lstm")


def test_l2_applies_to_the_cnn_lstm_only() -> None:
    model = EEGFuseFormer(config=EEGFuseFormer.Config(**STFT))
    groups = model.parameter_groups(learning_rate=0.01)
    decayed = {id(p) for p in groups[0]["params"]}
    assert groups[0]["weight_decay"] == 1e-5
    assert model.cnn_lstm is not None
    assert decayed == {id(p) for p in model.cnn_lstm.parameters()}
    assert "weight_decay" not in groups[1]
    assert len(decayed) + len(groups[1]["params"]) == len(list(model.parameters()))
