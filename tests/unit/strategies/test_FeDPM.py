import json
import types
from pathlib import Path
from typing import Any, Literal

import pytest
import torch

from kairots.models.FeDPM import SHARED, USAGE
from kairots.models.FeDPM import FeDPM as Model
from kairots.runtime.contracts import ClientState, Message
from kairots.strategies.FeDPM import FeDPM

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs/reproduce/FeDPM"


def _messages(
    memories: list[torch.Tensor],
    usages: list[torch.Tensor] | None = None,
    ids: list[int] | None = None,
) -> list[Message]:
    ids = ids or list(range(len(memories)))
    usages = usages or [torch.ones(memory.shape[0]) for memory in memories]
    return [
        Message(
            sender=f"client:{client}",
            receiver="server",
            tensors={SHARED: memory.clone(), USAGE: usage},
            scalars={"train_samples": float(index + 1)},
        )
        for index, (client, memory, usage) in enumerate(
            zip(ids, memories, usages, strict=True)
        )
    ]


def _model_config() -> Model.Config:
    return Model.Config(
        input_length=16,
        output_length=8,
        input_channels=3,
        output_channels=3,
        memory_size=8,
        memory_dimension=16,
        encoder_hidden=32,
        encoder_heads=4,
        decoder_width=16,
        decoder_hidden=32,
        decoder_heads=2,
    )


def test_client_fit_resets_usage_and_accumulates_over_epochs() -> None:
    """M09: usage is reset at the start of a round and accumulated over every local epoch."""
    torch.manual_seed(0)
    model = Model(config=_model_config())
    model.pmr.usage.fill_(100.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    batches = [(torch.randn(2, 16, 3), torch.randn(2, 8, 3)) for _ in range(3)]
    loss = FeDPM.Client().fit(
        learner=None,
        model=model,
        optimizer=optimizer,
        batches=batches,
        epochs=2,
        device=torch.device("cpu"),
        loss_function=None,
        reference_parameters={},
    )
    assert loss > 0.0
    assert model.pmr.usage.sum().item() == 2 * 3 * (2 * 3 * 4)


def test_only_the_memory_and_usage_cross_the_network() -> None:
    """M10: the uplink is the memory plus usage for cosine aggregation, the memory alone for fedavg."""
    parameters = {
        SHARED: torch.zeros(4, 2),
        USAGE: torch.ones(4),
        "decoder.output.weight": torch.ones(2, 2),
    }
    uplink, kept = FeDPM(config=FeDPM.Config()).split_state(parameters=parameters)
    assert set(uplink) == {SHARED, USAGE} and set(kept) == {
        USAGE,
        "decoder.output.weight",
    }
    uplink, kept = FeDPM(config=FeDPM.Config(aggregation="fedavg")).split_state(
        parameters=parameters
    )
    assert set(uplink) == {SHARED} and SHARED not in kept
    assert FeDPM.SERVER_SCORED is False


def test_cross_domain_edges_form_transitive_clusters() -> None:
    """M11: edges join prototypes of different domains above the threshold, and BFS takes connected components."""
    memories = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]),
        torch.tensor([[0.8, 0.6], [0.0, -1.0], [-1.0, 0.1]]),
        torch.tensor([[0.28, 0.96], [0.6, -0.8], [0.0, 1.0]]),
    ]
    strategy = FeDPM(
        config=FeDPM.Config(similarity_threshold=0.75, gamma=1.0, memory_fill="none")
    )
    merged = strategy.aggregate(uplinks=_messages(memories), global_params={})
    # Client 0's prototypes 0 and 1 have no edge, but join through (1, 0) and (2, 0) into one component of five.
    component = torch.stack(
        [memories[0][0], memories[0][1], memories[1][0], memories[2][0], memories[2][2]]
    ).mean(dim=0)
    torch.testing.assert_close(merged[SHARED][0], component)
    torch.testing.assert_close(
        merged[SHARED][1], torch.stack([memories[0][2], memories[1][2]]).mean(dim=0)
    )
    torch.testing.assert_close(
        merged[SHARED][2], torch.stack([memories[1][1], memories[2][1]]).mean(dim=0)
    )
    single = [torch.tensor([[1.0, 0.0], [0.99, 0.1]])]
    assert (
        FeDPM(config=FeDPM.Config(memory_fill="none"))
        .aggregate(uplinks=_messages(single), global_params={})[SHARED]
        .abs()
        .sum()
        == 0.0
    )


def test_gamma_caps_the_shared_slots_and_keeps_the_largest_clusters() -> None:
    """M12: at most floor(gamma * M) centroids, largest clusters first."""
    memories = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]),
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, -0.7], [-0.7, -0.7]]),
        torch.tensor([[1.0, 0.0], [-0.7, 0.7], [0.6, 0.8], [0.8, 0.6]]),
    ]
    strategy = FeDPM(
        config=FeDPM.Config(similarity_threshold=0.99, gamma=0.5, memory_fill="none")
    )
    merged = strategy.aggregate(uplinks=_messages(memories), global_params={})
    torch.testing.assert_close(merged[SHARED][0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(merged[SHARED][1], torch.tensor([0.0, 1.0]))
    assert merged[SHARED][2:].abs().sum() == 0.0
    capped = FeDPM(
        config=FeDPM.Config(similarity_threshold=0.99, gamma=0.25, memory_fill="none")
    )
    assert (
        capped.aggregate(uplinks=_messages(memories), global_params={})[SHARED][1:]
        .abs()
        .sum()
        == 0.0
    )


def test_completion_scores_follow_the_paper_or_the_official_code() -> None:
    """M13: paper score = usage / max - max cosine to other domains' unclustered prototypes; official = usage / max - mean cosine to all."""
    memories = [
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]),
        torch.tensor([[1.0, 0.0], [0.6, 0.8], [-0.6, -0.8]]),
    ]
    usages = [torch.tensor([5.0, 1.0, 1.0]), torch.ones(3)]
    # One shared centroid [1, 0]; client 0's unclustered [0, 1] and [0, -1] tie, so the stable order keeps them in place.
    paper = FeDPM(config=FeDPM.Config(similarity_threshold=0.99, gamma=0.34))
    paper.aggregate(uplinks=_messages(memories, usages, ids=[4, 7]), global_params={})
    assert set(paper.personalized) == {4, 7}
    torch.testing.assert_close(paper.personalized[4][0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(
        paper.personalized[4][1:], torch.tensor([[0.0, 1.0], [0.0, -1.0]])
    )
    scores = paper._scores(
        stacked=torch.stack(memories),
        usage=torch.tensor([5.0, 3.0, 1.0]),
        client=0,
        own=[1, 2],
        isolated=[1, 2, 4, 5],
    )
    torch.testing.assert_close(scores, torch.tensor([1.0 - 0.8, 1.0 / 3.0 - 0.8]))
    official = FeDPM(config=FeDPM.Config(reference="code"))
    third = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    scores = official._scores(
        stacked=torch.stack([memories[0], memories[1], third]),
        usage=torch.tensor([5.0, 3.0, 0.0]),
        client=0,
        own=[1, 2],
        isolated=[1, 2],
    )
    first = ((0.0 + 0.8 - 0.8) / 3 + (1.0 + 1.0 + 0.0) / 3) / 2
    second = ((0.0 - 0.8 + 0.8) / 3 + (-1.0 - 1.0 + 0.0) / 3) / 2
    torch.testing.assert_close(scores, torch.tensor([1.0 - first, 0.0 - second]))
    with pytest.raises(ValueError, match="another domain"):
        paper._scores(
            stacked=torch.stack(memories),
            usage=torch.ones(3),
            client=0,
            own=[1],
            isolated=[1],
        )


def test_initial_memory_comes_from_the_server_and_downlinks_are_per_domain() -> None:
    """M14: every domain starts from the server's memory; after aggregation each gets its own personalized memory."""
    experiment = types.SimpleNamespace(
        runtime=types.SimpleNamespace(seed=3), model=_model_config()
    )
    server = torch.randn(8, 16)
    strategy = FeDPM(config=FeDPM.Config())
    state = strategy.initial_client_state(
        global_params={SHARED: server}, client_id=1, experiment=experiment
    )
    assert (
        state.extra["client_id"] == 1
        and SHARED not in state.model_state
        and USAGE in state.model_state
    )
    assert torch.equal(
        strategy.build_downlink(global_params={SHARED: server}, client_id=1).tensors[
            SHARED
        ],
        server,
    )
    strategy.personalized = {1: torch.zeros(8, 16)}
    assert torch.equal(
        strategy.build_downlink(global_params={SHARED: server}, client_id=1).tensors[
            SHARED
        ],
        torch.zeros(8, 16),
    )
    local = FeDPM(config=FeDPM.Config(disable_memory_aggregation=True))
    state = local.initial_client_state(
        global_params={SHARED: server}, client_id=2, experiment=experiment
    )
    assert torch.equal(state.model_state[SHARED], server)


def test_aggregation_modes() -> None:
    """M15: fedavg weights by samples, local memory exchanges nothing, cosine keys memories by sender."""
    first, second = torch.zeros(4, 2), torch.ones(4, 2)
    fedavg = FeDPM(config=FeDPM.Config(aggregation="fedavg"))
    merged = fedavg.aggregate(
        uplinks=_messages([first, second]), global_params={SHARED: first}
    )
    torch.testing.assert_close(merged[SHARED], torch.full((4, 2), 2.0 / 3.0))
    assert fedavg.personalized == {}
    local = FeDPM(config=FeDPM.Config(disable_memory_aggregation=True))
    assert (
        local.build_downlink(global_params={SHARED: first}, client_id=0).tensors == {}
    )
    assert local.split_state(parameters={SHARED: first}) == ({}, {SHARED: first})
    assert local.aggregate(uplinks=[], global_params={SHARED: first}) == {SHARED: first}
    torch.manual_seed(0)
    memories = [torch.randn(4, 16), torch.randn(4, 16)]
    for fill in ("client_personalized", "random_isolated", "none"):
        cosine = FeDPM(config=FeDPM.Config(gamma=0.5, memory_fill=fill))
        merged = cosine.aggregate(
            uplinks=_messages(memories, ids=[3, 5]), global_params={}
        )
        assert merged[SHARED].shape == (4, 16)
        assert set(cosine.personalized) == (
            {3, 5} if fill == "client_personalized" else set()
        )
    with pytest.raises(ValueError, match="join_ratio"):
        FeDPM.Config(join_ratio=0.5)


@pytest.mark.parametrize(
    ("reference", "kind", "statistic", "expected"),
    [
        ("paper", "gaussian", "std", 2.0),
        ("paper", "laplace", "mean_abs", 2.0),
        ("code", "laplace", "mean_abs", 0.5),
        ("paper", "exponential", "mean", 2.0),
    ],
)
def test_privacy_noise_follows_the_reference(
    reference: Literal["paper", "code"],
    kind: Literal["gaussian", "laplace", "exponential"],
    statistic: str,
    expected: float,
) -> None:
    """M16: Normal(0, scale), Exponential(rate = 1 / scale) and Laplace with scale (paper) or 1 / scale (official)."""
    torch.manual_seed(0)
    strategy = FeDPM(
        config=FeDPM.Config(
            aggregation="fedavg",
            reference=reference,
            dp_noise=kind,
            dp_noise_scale=2.0,
        )
    )
    noise = strategy.aggregate(
        uplinks=_messages([torch.zeros(20000, 4)]), global_params={}
    )[SHARED]
    value = {"std": noise.std(), "mean_abs": noise.abs().mean(), "mean": noise.mean()}[
        statistic
    ]
    assert value.item() == pytest.approx(expected, rel=0.03)


def test_evaluation_uses_each_domains_personalized_memory() -> None:
    """M17: validation and test score every domain with its local modules and its personalized memory."""
    strategy = FeDPM(config=FeDPM.Config())
    strategy.personalized = {2: torch.ones(4, 2)}
    state = ClientState(
        model_state={"decoder.output.weight": torch.zeros(2, 2)}, extra={"client_id": 2}
    )
    parameters = strategy.client_parameters(
        global_params={SHARED: torch.zeros(4, 2)}, state=state
    )
    assert (
        torch.equal(parameters[SHARED], torch.ones(4, 2))
        and "decoder.output.weight" in parameters
    )


def _resolved(name: str) -> list[Any]:
    from kairots.__main__ import experiments

    return [
        experiment
        for _, experiment in experiments(path=str(CONFIGS / name), arguments=[])
    ]


def test_reproduce_configs_follow_the_paper() -> None:
    """M18-M22: paper hyperparameters and batch sizes, few-shot budgets and clients, ablations, noise, sensitivity, no excluded settings."""
    names = sorted(path.name for path in CONFIGS.glob("*.json"))
    panels = ("Dimension", "Gamma", "MemorySize", "PatchLength", "Threshold")
    assert names == [
        *(f"Fig5-FeDPM-{panel}.json" for panel in panels),
        "Table2-FeDPM-OfficialCode.json",
        "Table2-FeDPM.json",
        "Table3-FeDPM-FewShot10-NoExchange.json",
        "Table3-FeDPM-FewShot10.json",
        "Table3-FeDPM-FewShot5-NoExchange.json",
        "Table3-FeDPM-FewShot5.json",
        "Table4-FeDPM-Ablation.json",
        "Table5-FeDPM-Backbone.json",
        "Table6-FeDPM-Noise.json",
    ]
    batch = {
        "ETTh1": 32,
        "ETTh2": 32,
        "ETTm1": 64,
        "ETTm2": 64,
        "Electricity": 24,
        "JenaWeather": 64,
        "ExchangeRate": 24,
    }
    horizons = {
        "Table3-FeDPM-FewShot5.json": [96, 192],
        "Table3-FeDPM-FewShot5-NoExchange.json": [336, 720],
        "Table3-FeDPM-FewShot10.json": [96, 192, 336],
        "Table3-FeDPM-FewShot10-NoExchange.json": [720],
    }
    for name in names:
        values = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
        official = "OfficialCode" in name
        reference = "code" if official else "paper"
        assert (
            values["model"]["reference"] == reference
            and values["model"]["mustd"] is official
            and values["strategy"]["reference"] == reference
        )
        assert values["evaluation"]["selection_average"] == "client"
        assert (
            values["learner"]["learning_rate"] == 1e-5
            and values["learner"]["epochs"] == 5
        )
        assert (
            values["strategy"]["iterations"] == 100
            and values["evaluation"]["patience"] == 10
        )
        assert values["evaluation"]["loss"] == "SmoothL1"
        assert values["evaluation"]["metric_options"] == {"SmoothL1": {"beta": 0.1}}
        assert values["evaluation"]["metrics"] == {
            "validation": ["SmoothL1"],
            "test": ["SmoothL1"],
        }
        sources = [group["data"]["source"] for group in values["groups"]]
        for source in sources:
            expected = batch[source.get("variant", source["name"])]
            if official:  # get_params (lib/utils/data_utils.py:43-52).
                expected = 32 if source["name"] == "Electricity" else 128
            assert source["batch_size"] == expected
        if "FewShot" in name:
            split = values["data"]["split"]
            assert split["train_fraction"] == (0.05 if "FewShot5" in name else 0.1)
            assert (
                split["train_budget_from"] == "first"
                and split["train_budget_scaler"] == "full"
            )
            assert values["data"]["view"]["drop_last"] is False
            exchange = "NoExchange" not in name
            assert len(sources) == (5 if exchange else 4)
            assert (
                any(source["name"] == "ExchangeRate" for source in sources) == exchange
            )
            assert values["sweep"] == {"data.split.output_length": horizons[name]}
        else:
            assert len(sources) == 7
    ablation = json.loads(
        (CONFIGS / "Table4-FeDPM-Ablation.json").read_text(encoding="utf-8")
    )["sweep"]
    assert ablation[0] == {
        "strategy.aggregation": ["fedavg", "cos_similarity", "cos_similarity"],
        "strategy.disable_memory_aggregation": [False, True, False],
        "strategy.memory_fill": ["client_personalized", "client_personalized", "none"],
    }
    backbone = json.loads(
        (CONFIGS / "Table5-FeDPM-Backbone.json").read_text(encoding="utf-8")
    )["sweep"]
    assert backbone[0] == {"model.encoder_type": ["cnn", "fc", "gru", "lstm"]}
    noise = json.loads(
        (CONFIGS / "Table6-FeDPM-Noise.json").read_text(encoding="utf-8")
    )["sweep"]
    assert noise[0] == {"strategy.dp_noise": ["gaussian", "exponential", "laplace"]}
    text = " ".join((CONFIGS / name).read_text(encoding="utf-8") for name in names)
    assert "zero_shot" not in text and "onehot" not in text and "scheme" not in text


@pytest.mark.parametrize(
    "name",
    [
        "Table2-FeDPM-OfficialCode.json",
        "Table2-FeDPM.json",
        "Table3-FeDPM-FewShot5-NoExchange.json",
        "Table4-FeDPM-Ablation.json",
        "Table6-FeDPM-Noise.json",
        "Fig5-FeDPM-Dimension.json",
    ],
)
def test_reproduce_configs_resolve(name: str) -> None:
    """M18, M22: every reproduce config resolves to FeDPM experiments."""
    resolved = _resolved(name)
    assert resolved and all(
        experiment.strategy.name == "FeDPM" and experiment.model.name == "FeDPM"
        for experiment in resolved
    )
