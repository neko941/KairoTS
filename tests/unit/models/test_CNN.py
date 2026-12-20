from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kairots.models.CNN import CNN


def test_cnn_scores_classes_and_halves_length_between_blocks() -> None:
    model = CNN(config=CNN.Config(input_length=20, input_channels=3, num_classes=4))
    assert model(batch_x=torch.randn(2, 20, 3)).shape == (2, 4)
    # Three variables survive three 2x2 poolings (ceil_mode): 3 -> 2 -> 1 -> 1.
    deep = CNN(config=CNN.Config(input_length=20, input_channels=3, num_classes=4))
    assert deep(batch_x=torch.randn(1, 20, 3)).isfinite().all()
    assert isinstance(model.blocks[0].convolution, torch.nn.Conv2d)
    assert model.blocks[0].convolution.in_channels == 1
    assert isinstance(model.blocks[0].pool, torch.nn.MaxPool2d)
    assert isinstance(model.blocks[-1].pool, torch.nn.Identity)


def test_cnn_submodels_shrink_every_block_and_load_their_slice() -> None:
    from kairots.strategies.FederatedDropout import FederatedDropout
    from kairots.strategies.HeteroFL import HeteroFL

    config = CNN.Config(
        input_length=20, input_channels=3, num_classes=4, hidden_sizes=(8, 16)
    )
    global_params = dict(CNN(config=config).state_dict())
    for strategy in (
        HeteroFL(config=HeteroFL.Config(model_rates=(0.5,), join_ratio=1.0)),
        FederatedDropout(
            config=FederatedDropout.Config(model_rates=(0.5,), join_ratio=1.0)
        ),
    ):
        strategy.setup(experiment=SimpleNamespace(model=config))
        strategy.select_clients(client_ids=[0], current_iteration=0, seed=0)
        sub = strategy.submodel_config(config=config, rate=0.5)
        assert sub.hidden_sizes == (4, 8)
        message = strategy.build_downlink(global_params=global_params, client_id=0)
        CNN(config=sub).load_state_dict(message.tensors)
        if isinstance(strategy, HeteroFL):
            weight = global_params["blocks.1.convolution.weight"]
            assert torch.equal(
                message.tensors["blocks.1.convolution.weight"], weight[:8, :4]
            )
            assert torch.equal(
                message.tensors["classifier.weight"],
                global_params["classifier.weight"][:, :8],
            )


def test_fedgse_scores_each_cnn_block_width() -> None:
    from kairots.strategies.FedGSE import FedGSE

    config = CNN.Config(
        input_length=20, input_channels=3, num_classes=4, hidden_sizes=(8, 16)
    )
    strategy = FedGSE(
        config=FedGSE.Config(model_rates=(0.5,), join_ratio=1.0, similar=6)
    )
    strategy.setup(
        experiment=SimpleNamespace(
            model=config,
            runtime=SimpleNamespace(seed=0, device="cpu", num_gpus=0),
        )
    )
    strategy.pool = {0: (torch.randn(6, 20, 3), torch.randint(0, 4, (6,)))}
    scores = strategy._scores(
        global_params=dict(CNN(config=config).state_dict()), client_id=0
    )
    assert {field: len(score) for field, score in scores.items()} == {
        "hidden/0": 8,
        "hidden/1": 16,
    }


def test_fedgse_csl_labels_similar_data_with_the_sub_models_classes() -> None:
    from kairots.strategies.FedGSE import FedGSE

    config = CNN.Config(
        input_length=20, input_channels=3, num_classes=4, hidden_sizes=(8, 16)
    )
    strategy = FedGSE(
        config=FedGSE.Config(model_rates=(0.5,), join_ratio=1.0, similar=6)
    )
    strategy.setup(
        experiment=SimpleNamespace(
            model=config,
            runtime=SimpleNamespace(seed=0, device="cpu", num_gpus=0),
        )
    )
    strategy.pool = {0: (torch.randn(6, 20, 3), torch.randint(0, 4, (6,)))}
    strategy.history = {0: dict(CNN(config=config).state_dict())}
    _, labels = strategy._similar(client_id=0, global_model=CNN(config=config))
    # Algorithm 2: a pseudo label is a class, not the sub-model's logits.
    assert labels.dtype == torch.long and labels.shape == (6,)

    global_model = CNN(config=config).eval()
    with torch.no_grad():
        global_model.classifier.weight.zero_()
        global_model.classifier.bias.copy_(torch.arange(4))
    _, labels = strategy._similar(client_id=1, global_model=global_model)
    assert torch.equal(labels, torch.full((6,), 3))

    strategy.config.labels = "SPL"
    strategy.pool = {0: (torch.randn(6, 20, 3), torch.zeros(6, dtype=torch.long))}
    with pytest.raises(ValueError, match="SPL retained no public samples"):
        strategy._similar(client_id=1, global_model=global_model)


def test_fedgse_downlink_and_aggregation_use_the_selected_neurons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kairots.runtime.contracts import Message
    from kairots.strategies.FedGSE import MASK_PREFIX, FedGSE
    from kairots.strategies.Masked import Masked

    config = CNN.Config(
        input_length=20, input_channels=3, num_classes=4, hidden_sizes=(4,)
    )
    strategy = FedGSE(config=FedGSE.Config(model_rates=(0.5,), join_ratio=1.0))
    assert isinstance(strategy, Masked)
    strategy.setup(
        experiment=SimpleNamespace(
            model=config,
            runtime=SimpleNamespace(seed=0, device="cpu", num_gpus=0),
        )
    )
    strategy.select_clients(client_ids=[0], current_iteration=0, seed=0)
    monkeypatch.setattr(
        strategy,
        "_scores",
        lambda **_: {"hidden/0": torch.tensor([0.0, 3.0, 0.0, 2.0])},
    )
    global_params = dict(CNN(config=config).state_dict())
    name = "blocks.0.convolution.weight"
    global_params[name].fill_(1)
    message = strategy.build_downlink(global_params=global_params, client_id=0)
    assert message.tensors[name].shape == global_params[name].shape
    assert message.tensors[name][:, 0, 0, 0].tolist() == [0, 1, 0, 1]
    tensors = {
        key: value
        for key, value in message.tensors.items()
        if not key.startswith(MASK_PREFIX)
    }
    tensors = strategy.pack(tensors=tensors, positions=strategy.positions[0])
    assert tensors[name].shape[0] == 2
    tensors[name] = torch.full_like(tensors[name], 2)
    merged = strategy.aggregate(
        uplinks=[
            Message(
                sender="client:0",
                receiver="server",
                tensors=tensors,
                scalars={"train_samples": 1},
            )
        ],
        global_params=global_params,
    )
    assert merged[name][:, 0, 0, 0].tolist() == [1, 2, 1, 2]
    assert strategy.history[0][name][:, 0, 0, 0].tolist() == [0, 2, 0, 2]


def test_masked_update_zeros_pruned_weights_before_forward() -> None:
    from kairots.strategies.Masked import Masked

    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5, weight_decay=0.1)

    def fit_epoch(**kwargs: object) -> float:
        outputs = model(torch.ones(1, 2))
        assert outputs.tolist() == [[0.0, 1.0]]
        outputs.sum().backward()
        assert model.weight.grad is not None
        assert model.weight.grad.tolist() == [[0.0, 0.0], [1.0, 0.0]]
        optimizer.step()
        return outputs.sum().item()

    client = Masked.Client(
        client_id=0, positions={"weight": (torch.tensor([1]), torch.tensor([0]))}
    )
    client.fit(
        learner=SimpleNamespace(fit_epoch=fit_epoch),
        model=model,
        optimizer=optimizer,
        batches=(),
        epochs=1,
        device=torch.device("cpu"),
        loss_function=None,
        reference_parameters={},
    )
    assert torch.count_nonzero(model.weight).item() == 1


def test_fedgse_cumulative_batch_norm_weights_batches() -> None:
    from kairots.runtime.contracts import Message
    from kairots.strategies.FedGSE import FedGSE

    strategy = FedGSE(config=FedGSE.Config())
    name = "blocks.0.norm.running_mean"
    tracked = "blocks.0.norm.num_batches_tracked"
    answers = [
        SimpleNamespace(
            uplink=Message(
                sender=f"client:{index}",
                receiver="server",
                tensors={name: torch.tensor([mean])},
                scalars={"train_batches": count},
            )
        )
        for index, (mean, count) in enumerate(((2.0, 1), (6.0, 3)))
    ]
    result = strategy.refresh(
        global_params={name: torch.zeros(1), tracked: torch.tensor(0)},
        query=lambda **_: answers,
    )
    assert result[name].item() == 5.0
    assert result[tracked].item() == 4


def test_cnn_exits_score_every_held_classifier_and_cut_models_are_prefixes() -> None:
    from dataclasses import replace

    import torch

    from kairots.models.CNN import CNN

    for head in ("convolutional", "bottleneck"):
        config = CNN.Config(
            input_length=12,
            input_channels=3,
            num_classes=4,
            hidden_sizes=(4, 8, 16),
            exits=(0, 1),
            exit_head=head,
        )
        model = CNN(config=config)
        batch_x = torch.randn(2, 12, 3)
        scores = model.exit_scores(batch_x=batch_x)
        assert [tuple(score.shape) for score in scores] == [(2, 4)] * 3
        model.eval()
        assert torch.allclose(
            model.classification(batch_x=batch_x),
            model.exit_scores(batch_x=batch_x)[-1],
        )
        ensemble = CNN(config=replace(config, inference="ensemble"))
        ensemble.load_state_dict(model.state_dict())
        ensemble.eval()
        assert torch.allclose(
            ensemble.classification(batch_x=batch_x),
            torch.stack(model.exit_scores(batch_x=batch_x)).mean(0),
        )
        # Adaptive inference: a sample leaves at the first exit as sure as the
        # threshold, else at the deepest output.
        scores = model.exit_scores(batch_x=batch_x)
        sure = [score.softmax(-1).amax(-1) for score in scores]
        threshold = float(sure[0][0] + sure[0][1]) / 2
        confident = CNN(
            config=replace(config, inference="confident", exit_threshold=threshold)
        )
        confident.load_state_dict(model.state_dict())
        confident.eval()
        chosen = confident.classification(batch_x=batch_x)
        for row in range(2):
            exit_index = next(
                (index for index in range(2) if sure[index][row] >= threshold), 2
            )
            assert torch.allclose(chosen[row], scores[exit_index][row])
        always = CNN(config=replace(config, inference="confident", exit_threshold=1.0))
        always.load_state_dict(model.state_dict())
        always.eval()
        assert torch.allclose(always.classification(batch_x=batch_x), scores[-1])
        cut = CNN(config=replace(config, depth=2))
        assert set(cut.state_dict()) < set(model.state_dict())
        assert (
            not hasattr(cut, "classifier")
            and len(cut.exit_scores(batch_x=batch_x)) == 2
        )


def test_cnn_rejects_exits_that_do_not_fit() -> None:
    import pytest

    from kairots.models.CNN import CNN

    with pytest.raises(ValueError, match="exits"):
        CNN.Config(hidden_sizes=(4, 8), exits=(1,))
    with pytest.raises(ValueError, match="end at an exit"):
        CNN.Config(hidden_sizes=(4, 8, 16), exits=(0,), depth=2)
