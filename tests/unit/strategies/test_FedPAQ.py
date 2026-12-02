from __future__ import annotations

import math
from collections import Counter
from typing import Any

import pytest
import torch
from torch import Tensor

from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.FedAvg import FedAvg
from kairots.strategies.FedPAQ import FedPAQ


def _params() -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "weight": torch.randn(3, 5, generator=generator),
        "bias": torch.randn(3, generator=generator),
    }


def _numel(params: dict[str, Tensor]) -> int:
    return sum(value.numel() for value in params.values())


class _Worker:
    """Stands in for local SGD: returns `start + delta` as the client's model."""

    def __init__(self, *, delta: dict[str, Tensor], samples: int = 8) -> None:
        self.delta = delta
        self.samples = samples
        self.local_steps: int | None = None
        self.state: ClientState | None = None

    def update(self, *, job: Job, client: Any) -> Result:
        self.local_steps = job.local_steps
        self.state = job.state
        tensors = {
            name: value + self.delta[name]
            for name, value in job.downlink.tensors.items()
        }
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors=tensors,
                # What the real worker asks the strategy to send beside the tensors.
                scalars=FedPAQ(config=FedPAQ.Config()).uplink_scalars(
                    tensors=tensors, train_samples=self.samples
                ),
            ),
            state=ClientState(version=1),
            metrics={},
            train_samples=self.samples,
        )


def _job(*, strategy: Any, params: dict[str, Tensor], client_id: int) -> Job:
    return Job(
        operation_id=(0, client_id, "fit"),
        operation="fit",
        downlink=strategy.build_downlink(global_params=params, client_id=client_id),
        state=ClientState(),
        seed=1000 + client_id,
        client_id=client_id,
    )


@pytest.mark.parametrize("levels", [1, 4, 10])
def test_quantizer_is_the_low_precision_quantizer_of_example_1(levels: int) -> None:
    # Q_i(x) = ||x|| sign(x_i) xi_i, xi_i in {l/s, (l+1)/s};
    # P[(l+1)/s] = s|x_i|/||x|| - l.
    strategy = FedPAQ(config=FedPAQ.Config(levels=levels))
    vector = torch.tensor([3.0, -4.0, 0.5, 0.0, -1.25, 2.0])
    norm = vector.norm()
    generator = torch.Generator().manual_seed(0)
    draws = torch.stack(
        [strategy.quantize(vector=vector, generator=generator) for _ in range(20000)]
    )
    grid = draws.abs() / norm * levels
    assert torch.allclose(grid, grid.round(), atol=1e-4)
    scaled = vector.abs() / norm * levels
    lower = scaled.floor()
    # Only the two neighbouring levels, with the sign of x_i (0 stays 0).
    assert ((grid.round() == lower) | (grid.round() == lower + 1)).all()
    assert (draws.sign() * vector.sign() >= 0).all()
    assert torch.equal(draws[:, 3], torch.zeros(len(draws)))
    # P[upper level] = s|x_i|/||x|| - l.
    upper = (grid.round() == lower + 1).float().mean(dim=0)
    assert torch.allclose(upper, scaled - lower, atol=0.02)
    # Assumption 1: unbiased, variance <= q ||x||^2 with QSGD's
    # q = min(p / s^2, sqrt(p) / s).
    assert torch.allclose(draws.mean(dim=0), vector, atol=0.05)
    p = vector.numel()
    q = min(p / levels**2, math.sqrt(p) / levels)
    variance = (draws - vector).pow(2).sum(dim=1).mean()
    assert variance <= q * norm**2 * 1.02


def test_uplink_is_the_quantized_update_billed_in_bits() -> None:
    # The client sends Q(x_{k,tau} - x_k) of the whole model as one vector, one
    # norm: sign bit + ceil(log2(s + 1)) level bits per value, a 32-bit norm, no
    # sample count.
    params = _params()
    delta = {name: torch.full_like(value, 0.1) for name, value in params.items()}
    delta["bias"][0] = -0.3
    strategy = FedPAQ(config=FedPAQ.Config(levels=4))
    job = _job(strategy=strategy, params=params, client_id=0)
    result = strategy.client_update(worker=_Worker(delta=delta), job=job)
    uplink = result.uplink
    assert (uplink.sender, uplink.receiver) == ("client:0", "server")
    assert uplink.scalars == {}
    flat = torch.cat([delta[name].reshape(-1) for name in params])
    norm = flat.norm()
    decoded = torch.cat([uplink.tensors[name].reshape(-1) for name in params])
    grid = decoded.abs() / norm * 4
    # One norm for the whole update (not per tensor).
    assert torch.allclose(grid, grid.round(), atol=1e-4)
    assert (decoded.sign() * flat.sign() >= 0).all()
    p = _numel(params)
    assert uplink.encoded_bytes == math.ceil((p * (1 + 3) + 32) / 8)
    assert uplink.billed_bytes == math.ceil((p * 4 + 32) / 8)


@pytest.mark.parametrize("levels", [0, 1, 4, 8])
def test_billed_bytes_per_direction_against_fedavg(levels: int) -> None:
    params = _params()
    p = _numel(params)
    delta = {name: torch.full_like(value, 0.05) for name, value in params.items()}
    fedavg = FedAvg(config=FedAvg.Config())
    strategy = FedPAQ(config=FedPAQ.Config(levels=levels))
    # Downlink: the unquantized global model x_k, as in FedAvg (Algorithm 1 line 3).
    ours_down = strategy.build_downlink(global_params=params, client_id=2)
    fedavg_down = fedavg.build_downlink(global_params=params, client_id=2)
    assert ours_down.billed_bytes == fedavg_down.billed_bytes == 4 * p
    assert all(torch.equal(ours_down.tensors[name], params[name]) for name in params)
    # Uplink: FedAvg sends the model (pF bits, F = 32) and its sample count.
    fedavg_up = Message(
        sender="client:2",
        receiver="server",
        tensors={name: params[name] + delta[name] for name in params},
        scalars=fedavg.uplink_scalars(tensors=params, train_samples=8),
    )
    assert fedavg_up.billed_bytes == 4 * p + 4
    job = _job(strategy=strategy, params=params, client_id=2)
    ours_up = strategy.client_update(worker=_Worker(delta=delta), job=job).uplink
    if levels == 0:
        # No quantization: the paper's FedAvg baseline, raw update, no count.
        assert ours_up.encoded_bytes is None
        assert ours_up.billed_bytes == 4 * p
    else:
        bits = 1 + math.ceil(math.log2(levels + 1))
        assert ours_up.billed_bytes == math.ceil((p * bits + 32) / 8)
        assert ours_up.billed_bytes < fedavg_up.billed_bytes


def test_server_adds_the_unweighted_mean_quantized_update() -> None:
    # x_{k+1} = x_k + (1/r) sum_{i in S_k} Q(x^(i)_{k,tau} - x_k), whatever the
    # clients' sample counts.
    params = _params()
    strategy = FedPAQ(config=FedPAQ.Config(levels=2))
    uplinks = []
    for client_id, (shift, samples) in enumerate([(0.1, 1), (-0.2, 50), (0.4, 7)]):
        delta = {name: torch.full_like(value, shift) for name, value in params.items()}
        job = _job(strategy=strategy, params=params, client_id=client_id)
        result = strategy.client_update(
            worker=_Worker(delta=delta, samples=samples), job=job
        )
        uplinks.append(result.uplink)
    new = strategy.aggregate(uplinks=uplinks, global_params=params)
    for name, value in params.items():
        mean = torch.stack([message.tensors[name] for message in uplinks]).mean(dim=0)
        assert torch.allclose(new[name], value + mean)


def test_quantization_noise_is_independent_across_clients() -> None:
    # Lemma 3's 1/n factor needs independent quantizers at the nodes: the same
    # update at two clients decodes differently.
    params = _params()
    delta = {
        name: torch.linspace(-1, 1, value.numel()).view_as(value)
        for name, value in params.items()
    }
    strategy = FedPAQ(config=FedPAQ.Config(levels=1))
    decoded = [
        strategy.client_update(
            worker=_Worker(delta=delta),
            job=_job(strategy=strategy, params=params, client_id=client_id),
        ).uplink.tensors["weight"]
        for client_id in (0, 1)
    ]
    assert not torch.equal(decoded[0], decoded[1])


def test_server_samples_r_of_n_clients_uniformly() -> None:
    # r = ceil(n * join_ratio) distinct clients, every r-subset equally likely.
    strategy = FedPAQ(config=FedPAQ.Config(join_ratio=0.4))
    clients = list(range(5))
    subsets: Counter[tuple[int, ...]] = Counter()
    for seed in range(20000):
        chosen = strategy.select_clients(
            client_ids=clients, current_iteration=seed, seed=seed
        )
        assert len(chosen) == len(set(chosen)) == 2
        subsets[tuple(chosen)] += 1
    assert len(subsets) == math.comb(5, 2)
    expected = 20000 / math.comb(5, 2)
    assert all(abs(count - expected) < 0.1 * expected for count in subsets.values())


def test_explicit_participant_count_and_local_steps() -> None:
    params = _params()
    strategy = FedPAQ(
        config=FedPAQ.Config(local_steps=7, participants=2, join_ratio=0.2)
    )
    clients = list(range(5))
    selected = strategy.select_clients(client_ids=clients, current_iteration=0, seed=10)
    assert len(selected) == 2
    assert selected == strategy.select_clients(
        client_ids=clients, current_iteration=5, seed=10
    )
    worker = _Worker(
        delta={name: torch.ones_like(value) for name, value in params.items()}
    )
    strategy.client_update(
        worker=worker, job=_job(strategy=strategy, params=params, client_id=selected[0])
    )
    assert worker.local_steps == 7
    impossible = FedPAQ(config=FedPAQ.Config(participants=6))
    with pytest.raises(ValueError, match="exceeds available clients"):
        impossible.select_clients(client_ids=clients, current_iteration=0, seed=10)


def test_fedpaq_starts_each_period_without_optimizer_or_scheduler_state() -> None:
    params = _params()
    strategy = FedPAQ(config=FedPAQ.Config())
    job = _job(strategy=strategy, params=params, client_id=0)
    job.state.optimizer_state = {"stale": {"momentum": torch.tensor(3.0)}}
    job.state.scheduler_state = {"stale": True}
    worker = _Worker(
        delta={name: torch.ones_like(value) for name, value in params.items()}
    )
    strategy.client_update(worker=worker, job=job)
    assert worker.state is not None
    assert worker.state.version == job.state.version
    assert worker.state.optimizer_state == {}
    assert worker.state.scheduler_state == {}
    assert worker.state.model_state is job.state.model_state
    assert worker.state.extra is job.state.extra
    assert job.state.optimizer_state["stale"]["momentum"].item() == 3.0
    assert job.state.scheduler_state == {"stale": True}


def test_empty_model_update_has_an_empty_uplink() -> None:
    strategy = FedPAQ(config=FedPAQ.Config(levels=4))
    worker = _Worker(delta={})
    result = strategy.client_update(
        worker=worker, job=_job(strategy=strategy, params={}, client_id=0)
    )
    assert not result.uplink.tensors
    assert result.uplink.encoded_bytes == 0
    assert result.uplink.billed_bytes == 0


def test_levels_must_be_non_negative() -> None:
    with pytest.raises(ValueError, match="levels must be >= 0"):
        FedPAQ.Config(levels=-1)


def test_positive_step_and_participant_counts() -> None:
    with pytest.raises(ValueError):
        FedPAQ.Config(local_steps=0)
    with pytest.raises(ValueError):
        FedPAQ.Config(participants=0)


def test_fedpaq_quantizer_is_unbiased_on_its_grid_and_bills_encoded_bits() -> None:
    from kairots.strategies.FedPAQ import FedPAQ

    strategy = FedPAQ(config=FedPAQ.Config(levels=4))
    vector = torch.tensor([3.0, -4.0, 0.5, 0.0])
    generator = torch.Generator().manual_seed(0)
    draws = torch.stack(
        [strategy.quantize(vector=vector, generator=generator) for _ in range(4000)]
    )
    # Every value is sign * norm * k / levels, and the mean recovers the vector.
    grid = draws.abs() / vector.norm() * 4
    assert torch.allclose(grid, grid.round(), atol=1e-5)
    assert torch.allclose(draws.mean(dim=0), vector, atol=0.1)
    # 4 levels: 5 magnitudes in 3 bits + 1 sign bit per value, plus a 32-bit norm.
    assert strategy.encoded_bytes(numel=100) == 54
    off = FedPAQ(config=FedPAQ.Config(levels=0))
    assert torch.equal(off.quantize(vector=vector, generator=generator), vector)
    assert off.encoded_bytes(numel=100) is None
    message = Message(
        sender="client:0", receiver="server", tensors={"p": vector}, encoded_bytes=42
    )
    assert message.billed_bytes == 42
