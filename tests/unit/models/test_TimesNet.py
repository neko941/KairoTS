from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from typing import Any

import torch
from fixtures.paths import ROOT


def _timesnet_imputation_pair(
    *, input_length: int, channels: int, marks: int
) -> tuple[Any, Any]:
    import pytest

    reference = ROOT / "tmp" / "Time-Series-Library"
    if not reference.is_dir():
        pytest.skip("Time-Series-Library reference checkout is missing")
    sys.path.insert(0, str(reference))
    try:
        reference_model = importlib.import_module("models.TimesNet").Model
    except ImportError as error:
        pytest.skip(f"Time-Series-Library dependencies are unavailable: {error}")
    finally:
        # Other reference checkouts also ship top-level `models`/`layers`.
        sys.path.remove(str(reference))

    from kairots.models.TimesNet import TimesNet

    config = SimpleNamespace(
        task_name="imputation",
        seq_len=input_length,
        label_len=0,
        pred_len=0,
        top_k=2,
        d_model=8,
        d_ff=16,
        num_kernels=3,
        e_layers=2,
        enc_in=channels,
        c_out=channels,
        embed="timeF",
        freq="h",
        dropout=0.1,
        num_class=2,
    )
    torch.manual_seed(0)
    theirs = reference_model(configs=config).eval()
    ours = TimesNet(
        config=TimesNet.Config(
            head="Imputation",
            reconstruct=True,
            input_length=input_length,
            output_length=input_length,
            input_channels=channels,
            calendar_channels=marks,
            d_model=8,
            d_ff=16,
            encoder_layers=2,
            k=2,
            num_inception_kernels=3,
            dropout=0.1,
        )
    ).eval()
    for source, target in zip(theirs.parameters(), ours.parameters(), strict=True):
        assert source.shape == target.shape
        target.data.copy_(source.data)
    return theirs, ours


def test_timesnet_task_outputs_match_tslib_contract() -> None:
    import pytest

    reference = ROOT / "tmp" / "Time-Series-Library"
    if not reference.is_dir():
        pytest.skip("Time-Series-Library reference checkout is missing")
    sys.path.insert(0, str(reference))
    try:
        reference_model = importlib.import_module("models.TimesNet").Model
    except ImportError as error:
        pytest.skip(f"Time-Series-Library dependencies are unavailable: {error}")
    finally:
        # Other reference checkouts also ship top-level `models`/`layers`.
        sys.path.remove(str(reference))

    from kairots.models.TimesNet import TimesNet

    for head, task_name, input_length, output_length, channels, classes in (
        ("Forecasting", "long_term_forecast", 32, 8, 3, 4),
        ("Forecasting", "long_term_forecast", 96, 96, 3, 4),
        ("Forecasting", "anomaly_detection", 32, 32, 3, 4),
        ("Classification", "classification", 32, 0, 3, 4),
    ):
        torch.manual_seed(0)
        config = SimpleNamespace(
            **{
                "task_name": task_name,
                "seq_len": input_length,
                "label_len": 0,
                "pred_len": 0 if task_name == "anomaly_detection" else output_length,
                "top_k": 2,
                "d_model": 8,
                "d_ff": 16,
                "num_kernels": 3,
                "e_layers": 2,
                "enc_in": channels,
                "c_out": channels,
                "embed": "timeF",
                "freq": "h",
                "dropout": 0.1,
                "num_class": classes,
            }
        )
        theirs = reference_model(configs=config).eval()
        ours = TimesNet(
            config=TimesNet.Config(
                head=head,
                reconstruct=task_name == "anomaly_detection",
                input_length=input_length,
                output_length=output_length,
                input_channels=channels,
                num_classes=classes,
                d_model=config.d_model,
                d_ff=config.d_ff,
                encoder_layers=config.e_layers,
                k=config.top_k,
                num_inception_kernels=config.num_kernels,
                dropout=config.dropout,
            )
        ).eval()
        batch_x = torch.randn(2, input_length, channels)
        with torch.no_grad():
            if task_name == "classification":
                expected = theirs(batch_x, torch.ones(2, input_length), None, None)
            else:
                expected = theirs(batch_x, None, None, None)
            actual = ours(batch_x=batch_x)
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()


def test_timesnet_period_uses_paper_ceiling_for_nondivisible_frequency() -> None:
    from kairots.models.TimesNet import _TimesBlock

    time_length = 10
    time = torch.arange(time_length, dtype=torch.float32)
    features = torch.sin(2 * torch.pi * 3 * time / time_length)[None, :, None]
    block = _TimesBlock(d_model=1, d_ff=2, k=1, num_inception_kernels=2).eval()

    spectrum = torch.fft.rfft(features, dim=1)
    amplitudes = spectrum.abs().mean(dim=0).mean(dim=-1)
    frequency = int(torch.topk(amplitudes[1:], 1).indices[0]) + 1
    assert frequency == 3
    period = (time_length + frequency - 1) // frequency
    padded_length = ((time_length + period - 1) // period) * period
    padded = torch.cat(
        (features, features.new_zeros((1, padded_length - time_length, 1))), dim=1
    )
    arranged = padded.reshape(1, padded_length // period, period, 1).permute(0, 3, 1, 2)
    transformed = block.inception[2](
        features=block.inception[1](block.inception[0](features=arranged))
    )
    restored = transformed.permute(0, 2, 3, 1).reshape(1, -1, 1)[:, :time_length]
    expected = restored + features

    torch.testing.assert_close(block(features=features), expected)


def test_timesnet_imputation_matches_tslib_with_mask_aware_normalization() -> None:
    theirs, ours = _timesnet_imputation_pair(input_length=24, channels=3, marks=4)
    generator = torch.Generator().manual_seed(1)
    # Hidden positions are far from the observed mean, so statistics over all
    # positions (zeros included) would differ visibly from observed-only ones.
    values = torch.randn(2, 24, 3, generator=generator) + 5.0
    mask = (torch.rand(2, 24, 3, generator=generator) > 0.4).float()
    marks = torch.rand(2, 24, 4, generator=generator) - 0.5
    count = mask.sum(dim=1, keepdim=True)
    means = ((values * mask).sum(dim=1, keepdim=True) / count).detach()
    centered = (values - means).masked_fill(mask == 0, 0)
    stdev = torch.sqrt((centered.square().sum(dim=1, keepdim=True) / count) + 1e-5)
    normalized = centered / stdev
    actual_embeddings: list[torch.Tensor] = []
    hook = ours.body.encoder_embedding.register_forward_hook(
        lambda _module, _args, output: actual_embeddings.append(output)
    )
    with torch.no_grad():
        expected = theirs.enc_embedding(normalized, marks)
        actual = ours(batch_x=torch.cat([values * mask, mask, marks], dim=-1))
    hook.remove()
    assert torch.allclose(actual_embeddings[0], expected, atol=1e-5)
    assert actual.shape == values.shape


def test_timesnet_imputation_time_marks_change_the_output_as_in_tslib() -> None:
    theirs, ours = _timesnet_imputation_pair(input_length=24, channels=3, marks=4)
    generator = torch.Generator().manual_seed(2)
    values = torch.randn(2, 24, 3, generator=generator)
    mask = torch.ones(2, 24, 3)
    first = torch.rand(2, 24, 4, generator=generator) - 0.5
    second = first + 0.3
    with torch.no_grad():
        outputs = [
            ours(batch_x=torch.cat([values, mask, marks], dim=-1))
            for marks in (first, second)
        ]
        expected = theirs(values, second, None, None, mask)
    assert not torch.allclose(outputs[0], outputs[1], atol=1e-4)
    assert torch.allclose(outputs[1], expected, atol=1e-5)


def test_timesnet_forecasting_embeds_history_calendar_marks() -> None:
    import pytest

    from kairots.models.TimesNet import TimesNet

    with pytest.raises(ValueError, match="Forecasting or Imputation"):
        TimesNet.Config(head="Classification", calendar_channels=4)
    model = TimesNet(
        config=TimesNet.Config(
            input_length=24,
            output_length=8,
            input_channels=3,
            calendar_channels=4,
            d_model=8,
            d_ff=16,
            encoder_layers=1,
            k=2,
            num_inception_kernels=3,
        )
    ).eval()
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(2, 32, 3, generator=generator)
    values[:, 24:] = torch.nan
    marks = torch.rand(2, 32, 4, generator=generator) - 0.5
    with torch.no_grad():
        first = model(batch_x=torch.cat([values, marks], dim=-1))
        second = model(batch_x=torch.cat([values, marks + 0.3], dim=-1))
    assert first.shape == (2, 8, 3)
    assert first.isfinite().all()
    assert not torch.allclose(first, second, atol=1e-4)
