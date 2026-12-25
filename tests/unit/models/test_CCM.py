from typing import Any

import pytest
import torch

from kairots.models.CCM import CCM

SETTINGS: dict[str, dict[str, Any]] = {
    "DLinear": {},
    "TSMixer": {"hidden": 8, "dropout": 0.0},
    "PatchTST": {
        "d_model": 8,
        "d_ff": 16,
        "attention_heads": 2,
        "patch_length": 8,
        "stride": 4,
    },
    "TimesNet": {"d_model": 8, "d_ff": 8},
}


def _model(*, backbone: str = "DLinear", **fields: Any) -> CCM:
    base = dict(
        backbone=backbone,
        settings=SETTINGS[backbone],
        input_length=32,
        output_length=8,
        input_channels=3,
        hidden=16,
    )
    return CCM(config=CCM.Config(**{**base, **fields}))


@pytest.mark.parametrize("assignment", ["window", "batch"])
@pytest.mark.parametrize("backbone", SETTINGS)
def test_every_backbone_trains_every_parameter(backbone: str, assignment: str) -> None:
    torch.manual_seed(0)
    model = _model(backbone=backbone, assignment=assignment)
    before = model.assigner.prototypes.clone()
    output = model(batch_x=torch.randn(4, 32, 3))
    assert output.shape == (4, 8, 3)
    assert model.additional_loss is not None
    (output.square().mean() + model.additional_loss).backward()
    assert all(item.grad is not None for item in model.parameters())
    assert not torch.equal(before, model.assigner.prototypes)
    model.eval()
    before = model.assigner.prototypes.clone()
    model(batch_x=torch.randn(4, 32, 3))
    assert model.additional_loss is None
    assert torch.equal(before, model.assigner.prototypes)


def test_cluster_layers_are_weighted_by_the_probabilities() -> None:
    torch.manual_seed(0)
    model, batch_x = _model(revin=False).eval(), torch.randn(4, 32, 3)
    output = model(batch_x=batch_x)
    probability = model.cluster_probability
    assert probability is not None and probability.shape == (4, 3, 2)
    assert torch.allclose(probability.sum(dim=-1), torch.ones(4, 3))
    expected = torch.zeros(4, 8, 3)
    for cluster in range(2):
        one_hot = torch.zeros(4, 3, 2)
        one_hot[..., cluster] = 1
        alone = model.backbone(batch_x=batch_x, probability=one_hot)
        expected += alone * probability[:, None, :, cluster]
    assert torch.allclose(output, expected, atol=1e-5)


def test_window_assignment_does_not_depend_on_the_batch() -> None:
    torch.manual_seed(0)
    batch_x = torch.randn(4, 32, 3).cumsum(dim=1)
    for assignment in ("window", "batch"):
        model = _model(assignment=assignment).eval()
        together = model(batch_x=batch_x)[:1]
        same = torch.allclose(together, model(batch_x=batch_x[:1]), atol=1e-5)
        assert same is (assignment == "window")


def test_cluster_count_follows_the_ratio() -> None:
    ratios = {0.0: 1, 0.3: 3, 1.0: 7}
    for ratio, expected in ratios.items():
        model = _model(clusters=0, cluster_ratio=ratio, input_channels=7)
        assert model.clusters == expected


def test_cluster_loss_prefers_the_true_clusters() -> None:
    from kairots.models.CCM import _cluster_loss

    first, second = torch.zeros(1, 32), torch.full((1, 32), 10.0)
    series = torch.cat([first, first, second, second]).unsqueeze(0)
    right = torch.tensor([[[1.0, 0], [1, 0], [0, 1], [0, 1]]])
    wrong = torch.tensor([[[1.0, 0], [0, 1], [1, 0], [0, 1]]])
    losses = [
        _cluster_loss(series=series, membership=item, sigma=5.0)
        for item in (right, wrong)
    ]
    # Tr(S) = 4 and Tr(M^T S M) = 8 or 4.
    assert torch.allclose(torch.stack(losses), torch.tensor([-12.0, -4.0]))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"mlp_layers": 2}, "mlp_activation"),
        ({"mlp_activation": "relu"}, "mlp_activation"),
        ({"cluster_time_mixing": True}, "TSMixer"),
        ({"settings": {"revin": True}}, "revin"),
        ({"settings": {"unknown": 1}}, "unknown"),
    ],
)
def test_undefined_choices_are_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model(**fields)
