"""Every client holds the whole series; its train windows are dealt among the clients (PiXTime's federated benchmark).

Validation and test windows stay whole, so every client is scored on the complete test period.
The scaler is fitted on the whole train period, as one dataset scaler.
`contiguous` cuts the train windows into equal parts in time order (numpy `array_split`).
`iid` shuffles the train windows and gives each client an equal contiguous share of the shuffled order.
`dirichlet` gives each client `min_client_windows` windows plus a Dirichlet(`alpha`) share of the rest, in time order, the rounding remainder to client 0.
The last two follow WearTheClo/PiXTime@564c646 fl/partitioner.py (numpy legacy seeding)."""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np

from kairots.data.partitions._labeled import Concentrated
from kairots.limits import Range, check


@dataclass(kw_only=True)
class DealtWindows:
    @dataclass(kw_only=True)
    class Config(Concentrated.Config):
        name: str = "DealtWindows"
        num_clients: Annotated[int, Range(low=1)] = 8
        deal: Literal["iid", "dirichlet", "contiguous"] = "iid"
        min_client_windows: Annotated[int, Range(low=0)] = 10
        seed: int = 42

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        self.config = config

    def clients(self, *, source: Any) -> list[tuple[int, str, Any]]:
        if len(source.clients) != 1:
            raise ValueError("DealtWindows shares one series; the source has several")
        ((name, frame),) = source.clients
        if "sample" in frame.columns:
            raise ValueError("DealtWindows deals series windows, not samples")
        return [
            (client_id, f"{name}/{client_id}", frame)
            for client_id in range(self.config.num_clients)
        ]

    def deal(self, *, windows: list[Any], client_id: int) -> list[Any]:
        """The client's share of the train windows, in time order."""
        count, clients = len(windows), self.config.num_clients
        random = np.random.RandomState(self.config.seed)
        order = np.arange(count)
        if self.config.deal != "dirichlet":
            if self.config.deal == "iid":
                random.shuffle(order)
            sizes = np.full(clients, count // clients)
            sizes[: count % clients] += 1
        else:
            if count < self.config.min_client_windows * clients:
                raise ValueError("too few train windows to deal")
            remaining = count - self.config.min_client_windows * clients
            shares = random.dirichlet([self.config.alpha] * clients)
            sizes = self.config.min_client_windows + (shares * remaining).astype(int)
            sizes[0] += count - sizes.sum()
        start = int(sizes[:client_id].sum())
        return [
            windows[index] for index in sorted(order[start : start + sizes[client_id]])
        ]
