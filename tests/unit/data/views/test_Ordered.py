from __future__ import annotations

import torch


def test_ordered_view_never_shuffles() -> None:
    from kairots.data.views.Offline import Offline
    from kairots.data.views.Ordered import Ordered

    values = torch.arange(40.0).reshape(20, 2)
    windows = [(start, start + 4) for start in range(12)]
    options = {
        "values": values,
        "windows": windows,
        "input_length": 4,
        "output_length": 2,
        "offset_length": 0,
        "batch_size": 5,
        "generator": torch.Generator().manual_seed(0),
    }
    ordered = Ordered(config=Ordered.Config()).batches(**options, shuffle=True)
    expected = Offline(config=Offline.Config()).batches(**options, shuffle=False)
    assert all(
        torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])
        for left, right in zip(ordered, expected, strict=True)
    )
