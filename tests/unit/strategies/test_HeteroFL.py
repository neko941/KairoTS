from __future__ import annotations

from typing import Any

import torch
from torch import nn

from kairots.registry import get
from kairots.runtime.contracts import Message


def _heterofl(*, model: str, **widths: object) -> tuple[Any, Any, dict]:
    from types import SimpleNamespace

    from kairots.strategies.HeteroFL import HeteroFL

    config = get(category="models", name=model).Config(**widths)
    strategy = HeteroFL(
        config=HeteroFL.Config(model_rates=(1.0, 0.5), assignment="fix", join_ratio=1.0)
    )
    strategy.setup(experiment=SimpleNamespace(model=config))
    torch.manual_seed(0)
    model_type = get(category="models", name=model)
    global_params = dict(model_type(config=config).state_dict())
    strategy.select_clients(client_ids=[0, 1], current_iteration=0, seed=0)
    return strategy, config, global_params


def test_heterofl_keeps_the_first_positions_of_each_attention_head() -> None:
    strategy, config, global_params = _heterofl(
        model="Transformer",
        d_model=16,
        d_ff=32,
        attention_heads=4,
        encoder_layers=1,
        decoder_layers=1,
    )
    assert strategy.rates == {0: 1.0, 1: 0.5}
    message = strategy.build_downlink(global_params=global_params, client_id=1)
    query = global_params["encoder.0.attention.query.weight"]
    rows = [head * 4 + j for head in range(4) for j in range(2)]
    assert torch.equal(
        message.tensors["encoder.0.attention.query.weight"], query[rows, :8]
    )
    output = global_params["encoder.0.attention.output.weight"]
    assert torch.equal(
        message.tensors["encoder.0.attention.output.weight"], output[:8][:, rows]
    )
    assert torch.equal(
        message.tensors["encoder.0.feedforward.expand.weight"],
        global_params["encoder.0.feedforward.expand.weight"][:16, :8],
    )
    # The output layer keeps every output.
    assert message.tensors["projection.weight"].shape == (7, 8)
    sub = get(category="models", name="Transformer")(
        config=strategy.submodel_config(config=config, rate=0.5)
    )
    sub.load_state_dict(message.tensors)
    assert message.scalars == {"model_rate": 0.5}


def test_heterofl_averages_each_element_over_the_clients_holding_it() -> None:
    strategy, _, global_params = _heterofl(
        model="iTransformer",
        d_model=16,
        d_ff=32,
        attention_heads=4,
        encoder_layers=1,
        head="Classification",
        num_classes=3,
        input_length=10,
        input_channels=2,
    )
    uplinks = []
    for client_id, fill in ((0, 1.0), (1, 3.0)):
        sent = strategy.build_downlink(global_params=global_params, client_id=client_id)
        uplinks.append(
            Message(
                sender=f"client:{client_id}",
                receiver="server",
                tensors={k: torch.full_like(v, fill) for k, v in sent.tensors.items()},
            )
        )
    merged = strategy.aggregate(uplinks=uplinks, global_params=global_params)
    hidden = merged["encoder.0.feedforward.expand.weight"]
    assert torch.all(hidden[:16, :8] == 2.0) and torch.all(hidden[16:] == 1.0)
    # Classification flattens [tokens, d_model]: each token's first half is shared.
    head = merged["head.projection.weight"].view(3, 2, 16)
    assert torch.all(head[..., :8] == 2.0) and torch.all(head[..., 8:] == 1.0)


def test_heterofl_cuts_linear_feedforward_and_width_major_heads() -> None:
    """A linear `contract` reads d_ff (a multiple of d_model): its first columns, not chunks."""
    strategy, _, global_params = _heterofl(
        model="PatchTST",
        d_model=16,
        d_ff=64,
        attention_heads=4,
        encoder_layers=1,
        input_length=32,
        output_length=8,
        input_channels=2,
        patch_length=8,
        stride=8,
    )
    message = strategy.build_downlink(global_params=global_params, client_id=1)
    contract = "backbone.encoder.0.feedforward.contract.weight"
    assert torch.equal(message.tensors[contract], global_params[contract][:8, :32])
    # PatchTST's head reads [d_model, patches]: the first half of d_model, every patch.
    head = global_params["backbone.head.0.weight"]
    patches = head.shape[1] // 16
    assert torch.equal(
        message.tensors["backbone.head.0.weight"], head[:, : 8 * patches]
    )


def test_heterofl_keeps_at_least_one_position_per_head() -> None:
    strategy, config, _ = _heterofl(
        model="PatchTST", d_model=16, d_ff=32, attention_heads=4, encoder_layers=1
    )
    small = strategy.submodel_config(config=config, rate=0.0625)
    assert (small.d_model, small.d_ff) == (4, 2)
    assert strategy.submodel_config(config=config, rate=0.5).d_model == 8


def test_heterofl_scaler_divides_by_the_rate_in_training_only() -> None:
    from kairots.strategies.HeteroFL import HeteroFL

    client = HeteroFL.Client(rate=0.25, scaled=("0",))
    layer = nn.Linear(2, 2)
    output = torch.ones(2)
    assert torch.equal(client.scaler(layer.train(), (), output), output * 4)
    assert torch.equal(client.scaler(layer.eval(), (), output), output)


def test_heterofl_static_norm_takes_the_sample_weighted_client_statistics() -> None:
    from kairots.runtime.contracts import ClientState, Message, Result
    from kairots.strategies.Sliced import STATISTICS

    strategy, _, global_params = _heterofl(
        model="PatchTST", d_model=16, d_ff=32, attention_heads=4, encoder_layers=1
    )
    names = [
        name
        for name in global_params
        if name.endswith((".running_mean", ".running_var"))
    ]
    assert names

    def answer(value: float, samples: float) -> Result:
        return Result(
            operation_id=(0, 0, STATISTICS),
            uplink=Message(
                sender="client:0",
                receiver="server",
                tensors={
                    name: torch.full_like(global_params[name], value) for name in names
                },
                scalars={"train_samples": samples},
            ),
            state=ClientState(),
            metrics={},
            train_samples=int(samples),
        )

    asked = []

    def query(*, operation: str, tensors: dict) -> list:
        asked.append(operation)
        return [answer(1.0, 1.0), answer(4.0, 2.0)]

    refreshed = strategy.refresh(global_params=global_params, query=query)
    assert asked == [STATISTICS]
    assert all(
        torch.allclose(refreshed[name], torch.full_like(global_params[name], 3.0))
        for name in names
    )
    strategy.config.static_norm = False
    assert strategy.refresh(global_params=global_params, query=query) is global_params


def test_heterofl_mask_zeroes_missing_logits_and_averages_rows_over_holders() -> None:
    from kairots.runtime.contracts import Message
    from kairots.strategies.HeteroFL import HeteroFL
    from kairots.strategies.Sliced import _classifier

    client = HeteroFL.Client(rate=1.0, scaled=(), labels=(0, 2))
    logits = torch.ones(2, 3)
    assert torch.equal(
        client.masker(nn.Linear(1, 1).train(), (), logits),
        torch.tensor([[1.0, 0.0, 1.0]] * 2),
    )
    strategy, config, global_params = _heterofl(
        model="Transformer",
        head="Classification",
        num_classes=3,
        d_model=16,
        d_ff=32,
        attention_heads=4,
        encoder_layers=1,
    )
    weight, bias = _classifier(config=config)
    strategy.rates = {0: 1.0, 1: 1.0}

    def uplink(client_id: int, value: float, missing: int) -> Message:
        tensors = {name: torch.full_like(v, value) for name, v in global_params.items()}
        tensors[weight][missing] = float("nan")
        tensors[bias][missing] = float("nan")
        return Message(sender=f"client:{client_id}", receiver="server", tensors=tensors)

    merged = strategy.aggregate(
        uplinks=[uplink(0, 1.0, missing=1), uplink(1, 3.0, missing=2)],
        global_params=global_params,
    )
    # Label 0: both clients; label 1: client 1 only; label 2: client 0 only.
    assert torch.equal(merged[bias], torch.tensor([2.0, 3.0, 1.0]))
