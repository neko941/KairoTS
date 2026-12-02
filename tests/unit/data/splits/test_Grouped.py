from __future__ import annotations


def test_grouped_holds_out_a_seeded_share_of_clients() -> None:
    from kairots.data.splits.Grouped import Grouped

    def unseen(*, ratio: float, count: int) -> list[int]:
        split = Grouped(config=Grouped.Config(unseen_ratio=ratio, unseen_seed=3))
        return split.unseen(client_ids=list(range(count)))

    assert len(unseen(ratio=0.25, count=8)) == 2
    assert unseen(ratio=0.25, count=8) == unseen(ratio=0.25, count=8)
    assert unseen(ratio=0.0, count=8) == []
    assert len(unseen(ratio=0.9, count=2)) == 1
