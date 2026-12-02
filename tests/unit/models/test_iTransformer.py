from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace

import torch
from fixtures.paths import ROOT


def test_itransformer_forecasts_packed_calendar_inputs_and_backpropagates() -> None:
    from kairots.models.iTransformer import iTransformer

    config = iTransformer.Config(
        input_length=12,
        output_length=5,
        input_channels=3,
        output_channels=2,
        calendar_channels=4,
        d_model=8,
        d_ff=16,
        encoder_layers=1,
        attention_heads=2,
        dropout=0,
    )
    model = iTransformer(config=config)
    batch_x = torch.randn(2, 17, 7, requires_grad=True)
    forecast = model(batch_x=batch_x)
    assert forecast.shape == (2, 5, 2)
    assert torch.isfinite(forecast).all()
    forecast.mean().backward()
    assert batch_x.grad is not None
    assert torch.isfinite(batch_x.grad).all()


def test_itransformer_classifies_fixed_length_sequences() -> None:
    from kairots.models.iTransformer import iTransformer

    model = iTransformer(
        config=iTransformer.Config(
            head="Classification",
            input_length=8,
            input_channels=3,
            output_channels=3,
            num_classes=4,
            d_model=8,
            d_ff=16,
            encoder_layers=1,
            attention_heads=2,
            dropout=0,
        )
    )
    logits = model(batch_x=torch.randn(2, 8, 3))
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()


def test_itransformer_weights_are_independent_of_variate_count() -> None:
    from kairots.models.iTransformer import iTransformer

    source = iTransformer(
        config=iTransformer.Config(
            input_length=8,
            output_length=4,
            input_channels=7,
            output_channels=7,
            d_model=8,
            d_ff=16,
            encoder_layers=1,
            attention_heads=2,
        )
    )
    target = iTransformer(
        config=iTransformer.Config(
            input_length=8,
            output_length=4,
            input_channels=3,
            output_channels=3,
            d_model=8,
            d_ff=16,
            encoder_layers=1,
            attention_heads=2,
        )
    )
    target.load_state_dict(source.state_dict())
    forecast = target(batch_x=torch.randn(2, 8, 3))
    assert forecast.shape == (2, 4, 3)


def test_inverted_attention_variants_forecast_and_backpropagate() -> None:
    from kairots.models.iFlashformer import iFlashformer
    from kairots.models.iFlowformer import iFlowformer
    from kairots.models.iInformer import iInformer

    for model_type in (iFlashformer, iFlowformer, iInformer):
        model = model_type(
            config=model_type.Config(
                input_length=12,
                output_length=5,
                input_channels=3,
                output_channels=2,
                calendar_channels=4,
                d_model=8,
                d_ff=16,
                encoder_layers=1,
                attention_heads=2,
                dropout=0,
            )
        )
        batch_x = torch.randn(2, 17, 7, requires_grad=True)
        forecast = model(batch_x=batch_x)
        assert forecast.shape == (2, 5, 2)
        assert torch.isfinite(forecast).all()
        forecast.mean().backward()
        assert batch_x.grad is not None
        assert torch.isfinite(batch_x.grad).all()


def test_itransformer_forecast_matches_author_reference_without_final_norm() -> None:
    import pytest

    reference = ROOT / "tmp" / "Time-Series-Library"
    if not reference.is_dir():
        pytest.skip("Time-Series-Library reference checkout is missing")
    sys.path.insert(0, str(reference))
    try:
        importlib.import_module("reformer_pytorch")
    except ImportError:
        reformer_stub = ModuleType("reformer_pytorch")
        setattr(reformer_stub, "LSHSelfAttention", torch.nn.Identity)
        sys.modules["reformer_pytorch"] = reformer_stub
    try:
        reference_model = importlib.import_module("models.iTransformer").Model
    except ImportError as error:
        pytest.skip(f"Time-Series-Library dependencies are unavailable: {error}")
    finally:
        # Other reference checkouts also ship top-level `models`/`layers`.
        sys.path.remove(str(reference))

    from kairots.models.iTransformer import iTransformer

    config = SimpleNamespace(
        task_name="long_term_forecast",
        seq_len=12,
        pred_len=5,
        output_attention=False,
        use_norm=True,
        embed="timeF",
        freq="h",
        class_strategy="projection",
        enc_in=3,
        d_model=8,
        n_heads=2,
        e_layers=1,
        d_ff=16,
        factor=1,
        dropout=0.0,
        activation="gelu",
    )
    torch.manual_seed(10)
    theirs = reference_model(configs=config).eval()
    ours = iTransformer(
        config=iTransformer.Config(
            input_length=12,
            output_length=5,
            input_channels=3,
            output_channels=3,
            d_model=8,
            d_ff=16,
            encoder_layers=1,
            attention_heads=2,
            dropout=0.0,
        )
    ).eval()
    theirs.encoder.norm = None
    ours.encoder_embedding.value.load_state_dict(
        theirs.enc_embedding.value_embedding.state_dict()
    )
    reference_layer = theirs.encoder.attn_layers[0]
    actual_layer = ours.encoder[0]
    for ours_name, their_name in (
        ("attention.query", "attention.query_projection"),
        ("attention.key", "attention.key_projection"),
        ("attention.value", "attention.value_projection"),
        ("attention.output", "attention.out_projection"),
        ("feedforward.expand", "conv1"),
        ("feedforward.contract", "conv2"),
        ("attention_norm", "norm1"),
        ("feedforward_norm", "norm2"),
    ):
        actual_layer.get_submodule(ours_name).load_state_dict(
            reference_layer.get_submodule(their_name).state_dict()
        )
    ours.get_submodule("head.projection").load_state_dict(
        theirs.projection.state_dict()
    )

    batch_x = torch.randn(2, 12, 3)
    with torch.no_grad():
        expected = theirs(batch_x, None, None, None)
        actual = ours(batch_x=batch_x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
