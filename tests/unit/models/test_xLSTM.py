from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from fixtures.xlstm_upstream import copy_upstream_blocks

from kairots.models.xLSTM import xLSTM
from kairots.strategies.HeteroFL import HeteroFL
from kairots.strategies.Sliced import nested_grid


def _config(**fields: Any) -> xLSTM.Config:
    values: dict[str, Any] = dict(
        input_length=8,
        output_length=3,
        input_channels=2,
        output_channels=2,
        d_model=16,
        d_ff=32,
        heads=2,
        encoder_layers=2,
        slstm_at=(1,),
        conv1d_kernel_size=4,
        qkv_proj_blocksize=4,
        dropout=0.0,
    )
    values.update(fields)
    return xLSTM.Config(**values)


def test_xlstm_forecasting_and_classification_heads() -> None:
    torch.manual_seed(0)
    forecasting = xLSTM(config=_config()).eval()
    batch_x = torch.randn(3, 8, 2)
    output = forecasting(batch_x=batch_x)
    assert output.shape == (3, 3, 2)
    assert forecasting.encoder[0].feedforward is None
    assert forecasting.encoder[1].feedforward is not None

    classification = xLSTM(
        config=_config(
            head="Classification",
            output_length=0,
            output_channels=0,
            num_classes=4,
            slstm_at=(0, 1),
        )
    ).eval()
    logits = classification(batch_x=batch_x)
    assert logits.shape == (3, 4)
    assert all(block.feedforward is not None for block in classification.encoder)


def test_xlstm_encoder_matches_the_stack_of_blocks() -> None:
    torch.manual_seed(1)
    config = _config(slstm_at=(0, 1), add_post_blocks_norm=False)
    model = xLSTM(config=config).eval()
    batch_x = torch.randn(2, 8, 2)
    features = model.encoder_embedding(batch_x)
    for block in model.encoder:
        features = block(features=features)
    torch.testing.assert_close(model._encode(batch_x=batch_x), features)


def test_xlstm_encoder_is_causal() -> None:
    torch.manual_seed(2)
    model = xLSTM(config=_config(slstm_at=(0, 1))).eval()
    batch_x = torch.randn(2, 8, 2)
    changed = batch_x.clone()
    changed[:, 4:] += 1.0
    with torch.no_grad():
        original = model._encode(batch_x=batch_x)
        altered = model._encode(batch_x=changed)
    torch.testing.assert_close(original[:, :4], altered[:, :4])
    assert not torch.allclose(original[:, 4:], altered[:, 4:])


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"d_model": 15, "heads": 2}, "divide by heads"),
        ({"qkv_proj_blocksize": 5}, "qkv_proj_blocksize"),
        ({"slstm_at": (2,)}, "slstm_at"),
        ({"slstm_at": (-1,)}, "slstm_at"),
        ({"output_length": 0}, "output length"),
        ({"output_channels": 3}, "output_channels"),
        (
            {
                "head": "Classification",
                "output_length": 0,
                "output_channels": 0,
                "num_classes": 1,
            },
            "at least 2 classes",
        ),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_xlstm_config_limits(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**fields)


def test_xlstm_checks_the_input_shape() -> None:
    model = xLSTM(config=_config())
    with pytest.raises(ValueError, match="expects"):
        model(batch_x=torch.randn(2, 7, 2))
    with pytest.raises(ValueError, match="expects"):
        model(batch_x=torch.randn(2, 8, 3))


@pytest.mark.parametrize("head", ["Forecasting", "Classification"])
@pytest.mark.parametrize("slstm_at", [(), (0,), (1,), (0, 1)])
def test_xlstm_slices_both_block_types_and_heads(
    head: str, slstm_at: tuple[int, ...]
) -> None:
    fields: dict[str, Any] = {"head": head, "slstm_at": slstm_at}
    if head == "Classification":
        fields.update(output_length=0, output_channels=0, num_classes=3)
    config = _config(**fields)
    strategy = HeteroFL(
        config=HeteroFL.Config(model_rates=(1.0, 0.5), assignment="fix", join_ratio=1.0)
    )
    strategy.setup(
        experiment=SimpleNamespace(model=config, task=SimpleNamespace(name=head))
    )
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    global_params = dict(xLSTM(config=config).state_dict())
    sub_config = strategy.submodel_config(config=config, rate=0.5)
    assert sub_config.d_model == config.d_model // 2
    assert sub_config.d_ff == config.d_ff // 2
    message = strategy.build_downlink(global_params=global_params, client_id=1)
    submodel = xLSTM(config=sub_config).eval()
    submodel.load_state_dict(message.tensors)
    batch_x = torch.randn(2, 8, 2)
    with torch.no_grad():
        assert submodel(batch_x=batch_x).shape == (
            (2, 3) if head == "Classification" else (2, 3, 2)
        )


def test_xlstm_nested_grid_has_every_submodel_tensor() -> None:
    config = _config(slstm_at=(0, 1))
    sub_config = replace(config, d_model=8, d_ff=16)
    grid = nested_grid(full=config, sub=sub_config)
    sub = xLSTM(config=sub_config).state_dict()
    assert grid.keys() == sub.keys()
    for name, axes in grid.items():
        assert [len(axis) for axis in axes] == list(sub[name].shape), name


def test_xlstm_dropout_and_bias_stay_out_of_the_feedforward() -> None:
    """The official stack hands both to its recurrent layers only."""
    block: Any = xLSTM(config=_config(slstm_at=(1,), dropout=0.5, bias=True)).encoder
    assert block[0].xlstm.projection_up.bias is not None
    assert block[1].feedforward.expand.bias is None
    assert block[1].feedforward.contract.bias is None
    assert not any(
        isinstance(module, torch.nn.Dropout)
        for module in block[1].feedforward.modules()
    )


@pytest.mark.upstream
@pytest.mark.parametrize("slstm_at", [(1,), (0, 1)])
def test_xlstm_stack_matches_upstream_block_stack(slstm_at: tuple[int, ...]) -> None:
    xlstm: Any = pytest.importorskip("xlstm")
    feedforward_config = xlstm.FeedForwardConfig
    mlstm_block_config = xlstm.mLSTMBlockConfig
    mlstm_layer_config = xlstm.mLSTMLayerConfig
    slstm_block_config = xlstm.sLSTMBlockConfig
    slstm_layer_config = xlstm.sLSTMLayerConfig
    block_stack = xlstm.xLSTMBlockStack
    block_stack_config = xlstm.xLSTMBlockStackConfig

    torch.manual_seed(3)
    context_length = 9
    upstream_config = block_stack_config(
        mlstm_block=mlstm_block_config(
            mlstm=mlstm_layer_config(
                embedding_dim=16,
                num_heads=2,
                conv1d_kernel_size=4,
                qkv_proj_blocksize=4,
                proj_factor=2.0,
                bias=False,
                dropout=0.0,
                context_length=context_length,
            )
        ),
        slstm_block=slstm_block_config(
            slstm=slstm_layer_config(
                embedding_dim=16,
                num_heads=2,
                conv1d_kernel_size=4,
                group_norm_weight=True,
                dropout=0.0,
                backend="vanilla",
                dtype="float32",
                batch_size=2,
            ),
            feedforward=feedforward_config(proj_factor=1.3, bias=False, dropout=0.0),
        ),
        context_length=context_length,
        num_blocks=2,
        embedding_dim=16,
        add_post_blocks_norm=True,
        bias=False,
        dropout=0.0,
        slstm_at=list(slstm_at),
    )
    upstream = block_stack(config=upstream_config).eval()
    ours = xLSTM(
        config=_config(
            slstm_at=slstm_at,
            d_model=16,
            d_ff=64,
            encoder_layers=2,
        )
    ).eval()
    with torch.no_grad():
        copy_upstream_blocks(ours=ours.encoder, upstream=upstream.blocks)
        encoder_norm: Any = ours.encoder_norm
        encoder_norm.weight.copy_(upstream.post_blocks_norm.weight)
    features = torch.randn(2, context_length, 16)
    with torch.no_grad():
        actual = features
        for block in ours.encoder:
            actual = block(features=actual)
        actual = ours.encoder_norm(actual)
        expected = upstream(features)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
