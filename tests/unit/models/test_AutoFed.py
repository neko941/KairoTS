"""AutoFed: channel layout, true values in training, the adaptive loss, and both decoder forms."""

from typing import Any

import pytest
import torch

from kairots.models.AutoFed import AutoFed, chebyshev_supports


def _model(*, sensors: int = 4, **options: Any) -> AutoFed:
    torch.manual_seed(0)
    return AutoFed(
        config=AutoFed.Config(
            input_length=6,
            output_length=3,
            input_channels=sensors * 2,
            output_channels=sensors * 2,
            channel_names=tuple(
                f"{sensor}/{feature}" for sensor in range(sensors) for feature in "ab"
            ),
            hidden=8,
            **options,
        )
    )


@pytest.mark.parametrize("reference", ["code", "paper"])
@pytest.mark.parametrize("use_denoiser", [True, False])
def test_every_form_trains_every_part(reference: str, use_denoiser: bool) -> None:  # noqa: FBT001 # positional: pytest parameters
    model = _model(reference=reference, use_denoiser=use_denoiser, graph_layers=2)
    batch_x, batch_y = torch.randn(5, 6, 8), torch.randn(5, 3, 8)
    model.teacher = batch_y
    prediction = model(batch_x=batch_x)
    assert prediction.shape == batch_y.shape
    loss = (prediction - batch_y).abs().mean()
    assert (model.additional_loss is not None) == use_denoiser
    if model.additional_loss is not None:
        loss = loss + model.additional_loss
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_the_reconstruction_weight_is_the_ratio_of_the_errors() -> None:
    model = _model()
    batch_x, batch_y = torch.randn(5, 6, 8), torch.randn(5, 3, 8)
    model.teacher = batch_y
    prediction = model(batch_x=batch_x)
    values = batch_x[..., model.columns]
    assert model.denoiser is not None and model.additional_loss is not None
    _, restored = model.denoiser(values=values)
    error = (restored - values).abs().mean()
    expected = error**2 / (prediction - batch_y).abs().mean()
    torch.testing.assert_close(model.additional_loss, expected)


def test_true_values_reach_only_later_steps_of_training() -> None:
    model = _model()
    batch_x, batch_y = torch.randn(5, 6, 8), torch.randn(5, 3, 8)
    changed = batch_y.clone()
    changed[:, 1] += 1
    outputs = []
    for teacher in (batch_y, changed):
        model.teacher = teacher
        outputs.append(model(batch_x=batch_x))
    torch.testing.assert_close(outputs[0][:, :2], outputs[1][:, :2])
    assert not torch.allclose(outputs[0][:, 2], outputs[1][:, 2])
    model.eval()
    free = model(batch_x=batch_x)
    model.teacher = changed
    torch.testing.assert_close(model(batch_x=batch_x), free)
    assert model.additional_loss is None


def test_the_paper_form_reads_no_true_values() -> None:
    model = _model(reference="paper")
    batch_x = torch.randn(5, 6, 8)
    outputs = []
    for _ in range(2):
        model.teacher = torch.randn(5, 3, 8)
        outputs.append(model(batch_x=batch_x))
    torch.testing.assert_close(outputs[0], outputs[1])


def test_the_paper_decoder_starts_with_the_prompt() -> None:
    model = _model(reference="paper").eval()
    seen = []
    model.decoder[0].register_forward_pre_hook(
        lambda module, arguments, options: seen.append(options), with_kwargs=True
    )
    prompts, states = [], []
    model.adapter.register_forward_hook(
        lambda module, arguments, output: prompts.append(output)
    )
    model.encoder[0].register_forward_hook(
        lambda module, arguments, output: states.append(output)
    )
    model(batch_x=torch.randn(2, 6, 8))
    torch.testing.assert_close(seen[0]["values"].flatten(0, 1), prompts[0])
    torch.testing.assert_close(seen[0]["state"], states[-1])
    # The next token is the decoder's own output.
    torch.testing.assert_close(seen[1]["values"], seen[1]["state"])


def test_training_without_the_true_horizon_is_refused() -> None:
    with pytest.raises(RuntimeError, match="learner Gradient"):
        _model()(batch_x=torch.randn(2, 6, 8))


def test_chebyshev_terms() -> None:
    embedding = torch.randn(3, 5)
    identity, links, second, third = chebyshev_supports(embedding=embedding, terms=4)
    torch.testing.assert_close(links.sum(1), torch.ones(3))
    torch.testing.assert_close(second, 2 * links @ links - identity)
    torch.testing.assert_close(third, 2 * links @ second - links)
