from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from kairots.schedulers.Constant import Constant
from kairots.schedulers.Cosine import Cosine
from kairots.schedulers.HoldCosine import HoldCosine
from kairots.schedulers.OneCycle import OneCycle


def _optimizer() -> torch.optim.Optimizer:
    return torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=1.0)


def test_cosine_follows_closed_form_and_resumes_from_state() -> None:
    optimizer = _optimizer()
    scheduler = Cosine(config=Cosine.Config()).build(optimizer=optimizer, iterations=4)
    for _ in range(2):
        optimizer.step()
        scheduler.step()
    # A client's next round rebuilds both from its saved state.
    resumed_optimizer = _optimizer()
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed = Cosine(config=Cosine.Config()).build(
        optimizer=resumed_optimizer, iterations=4
    )
    resumed.load_state_dict(scheduler.state_dict())
    resumed_optimizer.step()
    resumed.step()
    expected = 0.5 * (1 + math.cos(math.pi * 3 / 4))
    assert math.isclose(resumed_optimizer.param_groups[0]["lr"], expected)


def test_constant_keeps_the_learning_rate() -> None:
    optimizer = _optimizer()
    scheduler = Constant(config=Constant.Config()).build(
        optimizer=optimizer, iterations=4
    )
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == 1.0


def test_one_cycle_advances_per_optimizer_step() -> None:
    optimizer = _optimizer()
    scheduler = OneCycle(config=OneCycle.Config(maximum_rate=0.1)).build(
        optimizer=optimizer, iterations=100
    )
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(100):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert max(rates) == pytest.approx(0.1)
    assert rates[-1] < rates[0]


def test_one_cycle_rejects_empty_training_budget() -> None:
    optimizer = _optimizer()
    with pytest.raises(ValueError, match="at least one optimizer step"):
        OneCycle(config=OneCycle.Config()).build(optimizer=optimizer, iterations=0)


def test_one_cycle_rejects_nonpositive_maximum_rate() -> None:
    with pytest.raises(ValueError, match="maximum_rate must be > 0"):
        OneCycle.Config(maximum_rate=0)


def test_one_cycle_resume_continues_at_the_saved_rate() -> None:
    optimizer = _optimizer()
    scheduler = OneCycle(config=OneCycle.Config()).build(
        optimizer=optimizer, iterations=8
    )
    for _ in range(4):
        optimizer.step()
        scheduler.step()
    expected_rate = optimizer.param_groups[0]["lr"]

    resumed_optimizer = _optimizer()
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed = OneCycle(config=OneCycle.Config()).build(
        optimizer=resumed_optimizer, iterations=8
    )
    resumed.load_state_dict(scheduler.state_dict())
    for group, rate in zip(
        resumed_optimizer.param_groups, resumed.get_last_lr(), strict=True
    ):
        group["lr"] = rate
    assert resumed_optimizer.param_groups[0]["lr"] == expected_rate

    optimizer.step()
    scheduler.step()
    resumed_optimizer.step()
    resumed.step()
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(
        optimizer.param_groups[0]["lr"]
    )


def test_cosine_decay_iterations_then_holds_minimum() -> None:
    optimizer = _optimizer()
    scheduler = Cosine(config=Cosine.Config(decay_iterations=2)).build(
        optimizer=optimizer, iterations=10
    )
    rates = []
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert math.isclose(rates[0], 0.5) and rates[1:] == [0.0, 0.0, 0.0]
    # The worker rebuilds the schedule every update on the annealed optimizer.
    state = scheduler.state_dict()
    rebuilt = Cosine(config=Cosine.Config(decay_iterations=2)).build(
        optimizer=optimizer, iterations=10
    )
    rebuilt.load_state_dict(state)
    optimizer.step()
    rebuilt.step()
    assert optimizer.param_groups[0]["lr"] == 0.0


def test_cosine_warms_up_linearly_then_anneals() -> None:
    optimizer = _optimizer()
    scheduler = Cosine(config=Cosine.Config(warmup_iterations=2)).build(
        optimizer=optimizer, iterations=4
    )
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    # Base 1.0: half, full, then a cosine over the remaining two steps.
    assert rates == [0.5, 1.0, 1.0, 0.5, 0.0]


def test_exponential_first_factor_matches_an_unstepped_one_cycle_then_type3() -> None:
    from torch.optim.lr_scheduler import OneCycleLR

    from kairots.schedulers.Exponential import Exponential

    rate, epochs = 0.001, 8
    official = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=rate)
    OneCycleLR(official, max_lr=rate, epochs=epochs, steps_per_epoch=10, pct_start=0.3)
    expected = []
    for epoch in range(1, epochs + 1):
        expected.append(official.param_groups[0]["lr"])
        # XLinear utils/tools.py, lradj "type3", applied after each epoch.
        new = rate if epoch < 3 else rate * 0.9 ** (epoch - 3)
        official.param_groups[0]["lr"] = new
    assert official.param_groups[0]["betas"] == (0.95, 0.999)
    ours = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=rate)
    scheduler = Exponential(
        config=Exponential.Config(factor=0.9, hold=3, first_factor=0.04)
    ).build(optimizer=ours, iterations=epochs)
    rates = []
    for _ in range(epochs):
        rates.append(ours.param_groups[0]["lr"])
        scheduler.step()
    assert rates == pytest.approx(expected, rel=1e-12)


def test_hold_cosine_follows_the_official_xlstm_mixer_epochs() -> None:
    optimizer = _optimizer()
    scheduler = HoldCosine(config=HoldCosine.Config()).build(
        optimizer=optimizer, iterations=40
    )
    rates = []
    for _ in range(40):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    cosine = [0.49 * (1 + math.cos(math.pi * k / 15)) for k in range(15)]
    # Official epochs count from 1: 4 at the full rate, 2 held, then the cosine's 15.
    expected = [1.0] * 4 + [0.98] * 2 + cosine + [cosine[-1]] * 19
    assert rates == pytest.approx(expected)
