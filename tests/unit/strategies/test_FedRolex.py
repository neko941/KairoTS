from __future__ import annotations

import torch

from kairots.strategies.FedRolex import FedRolex


def test_fedrolex_window_rolls_one_position_a_round_and_wraps() -> None:
    strategy = FedRolex(config=FedRolex.Config(model_rates=(0.5,), join_ratio=1.0))
    strategy.select_clients(client_ids=[0], current_iteration=0, seed=0)
    assert strategy.indices(field="d_model", width=8, keep=4, client_id=0).tolist() == [
        0,
        1,
        2,
        3,
    ]
    strategy.select_clients(client_ids=[0], current_iteration=6, seed=0)
    assert strategy.indices(field="d_model", width=8, keep=4, client_id=0).tolist() == [
        0,
        1,
        6,
        7,
    ]


def test_fedrolex_overlap_advances_by_the_window() -> None:
    strategy = FedRolex(
        config=FedRolex.Config(model_rates=(0.5,), overlap=0.0, join_ratio=1.0)
    )
    strategy.select_clients(client_ids=[0], current_iteration=1, seed=0)
    # 1 + floor(0.5 * 1 * 8) = 5 positions a round.
    assert torch.equal(
        strategy.indices(field="d_ff", width=8, keep=4, client_id=0),
        torch.tensor([0, 5, 6, 7]),
    )
