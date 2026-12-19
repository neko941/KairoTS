from typing import Any

import torch
from torch.nn import functional

from kairots.models.Transformer import Transformer, _Attention

SMALL: dict[str, Any] = dict(
    input_length=16, output_length=4, input_channels=3, d_model=8, d_ff=16, dropout=0.0
)


def test_transformer_decoder_self_attention_is_causal() -> None:
    torch.manual_seed(0)
    attention = _Attention(
        config=Transformer.Config(**SMALL, label_length=8, attention_heads=2),
        causal=True,
    ).eval()
    inputs = torch.randn(2, 6, 8)
    changed = inputs.clone()
    changed[:, 4:] += 1
    assert torch.allclose(
        attention(inputs, inputs)[:, :4], attention(changed, changed)[:, :4]
    )
    assert not torch.allclose(
        attention(inputs, inputs)[:, 4:], attention(changed, changed)[:, 4:]
    )


def test_transformer_classification_is_the_encoder_and_a_flatten_head() -> None:
    """Time-Series-Library classification: encoder, GELU, flatten [time, d_model], linear; no decoder."""
    torch.manual_seed(0)
    model = Transformer(
        config=Transformer.Config(
            head="Classification",
            input_length=12,
            input_channels=3,
            d_model=8,
            d_ff=16,
            attention_heads=2,
            num_classes=4,
        )
    ).eval()
    assert not any(name.startswith("decoder") for name, _ in model.named_parameters())
    batch_x = torch.randn(5, 12, 3)
    encoded = model.encode(history=batch_x, marks=None)
    expected = model.head.projection(functional.gelu(encoded).flatten(1))
    torch.testing.assert_close(model(batch_x=batch_x), expected)
    assert expected.shape == (5, 4)


def test_transformer_step_sizes_start_at_one_and_kept_layers_keep_names() -> None:
    from dataclasses import replace

    import torch

    from kairots.models.Transformer import Transformer

    config = Transformer.Config(
        head="Classification",
        input_length=8,
        input_channels=2,
        d_model=8,
        d_ff=16,
        attention_heads=2,
        encoder_layers=3,
        num_classes=3,
    )
    torch.manual_seed(0)
    plain = Transformer(config=config).eval()
    stepped = Transformer(config=replace(config, step_sizes=True)).eval()
    stepped.load_state_dict({**stepped.state_dict(), **plain.state_dict()})
    batch_x = torch.randn(2, 8, 2)
    assert torch.allclose(
        plain.classification(batch_x=batch_x), stepped.classification(batch_x=batch_x)
    )
    skipped = Transformer(config=replace(config, step_sizes=True, kept_layers=(0, 2)))
    assert not any(name.startswith("encoder.1.") for name in skipped.state_dict())
    assert "encoder.2.attention_step" in skipped.state_dict()
