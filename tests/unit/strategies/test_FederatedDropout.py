from __future__ import annotations

import torch

from kairots.registry import get


def test_federated_dropout_keeps_one_random_draw_per_width() -> None:
    """Every tensor of a width keeps the same random positions; a new round redraws them."""
    from types import SimpleNamespace

    from kairots.strategies.FederatedDropout import FederatedDropout

    config = get(category="models", name="Transformer").Config(
        d_model=16, d_ff=16, attention_heads=4, encoder_layers=1, decoder_layers=1
    )
    strategy = FederatedDropout(
        config=FederatedDropout.Config(model_rates=(0.5,), join_ratio=1.0)
    )
    strategy.setup(experiment=SimpleNamespace(model=config))
    torch.manual_seed(0)
    global_params = dict(
        get(category="models", name="Transformer")(config=config).state_dict()
    )
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    grid = strategy.grid
    sub = strategy.submodel_config(config=config, rate=0.5)
    shapes = {
        k: v.shape
        for k, v in get(category="models", name="Transformer")(config=sub)
        .state_dict()
        .items()
    }

    def kept(name: str, axis: int, client_id: int = 1) -> list[int]:
        full = global_params[name].shape
        return grid(name=name, full=full, sub=shapes[name], client_id=client_id)[
            axis
        ].tolist()

    model = kept("encoder.0.attention_norm.weight", 0)
    hidden = kept("encoder.0.feedforward.expand.weight", 0)
    assert len(model) == 8 and model != list(range(8))
    # d_model == d_ff, but each width has its own draw, shared by the tensors using it.
    assert hidden != model
    assert kept("encoder.0.feedforward.contract.weight", 1) == hidden
    assert kept("encoder.0.feedforward.expand.weight", 1) == model
    assert kept("encoder.0.attention.query.weight", 1) == model
    heads = kept("encoder.0.attention.query.weight", 0)
    within = [p % 4 for p in heads[:2]]
    assert heads == [h * 4 + p for h in range(4) for p in within]
    assert kept("encoder.0.attention.output.weight", 1) == heads
    assert kept("encoder.0.attention_norm.weight", 0, client_id=0) != model
    # Feed-forward and head widths are drawn per layer; d_model is shared.
    assert kept("decoder.0.feedforward.expand.weight", 0) != hidden
    assert kept("decoder.0.self_attention.query.weight", 0) != heads
    assert kept("decoder.0.feedforward.expand.weight", 1) == model
    strategy.select_clients(client_ids=[0, 1], current_iteration=1, seed=0)
    assert kept("encoder.0.attention_norm.weight", 0) != model
    message = strategy.build_downlink(global_params=global_params, client_id=1)
    get(category="models", name="Transformer")(config=sub).load_state_dict(
        message.tensors
    )
