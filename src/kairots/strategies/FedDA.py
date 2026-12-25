"""Aggregate inside and across client clusters with attention to a model trained on shared profiles.

Title: Dual Attention-Based Federated Learning for Wireless Traffic Prediction
Authors: Zhang et al.
Venue: IEEE Conference on Computer Communications, 2021
DOI: 10.1109/INFOCOM42981.2021.9488883
Preprint: arXiv:2110.05183v1
Code: https://github.com/chuanting/FedDA/tree/facbc04f0d6a9223ce8304093fdfea0af7dbce6d
ID: 1766
Family: Traditional
Tasks: Forecasting

Before the first round every client sends one standardized profile: the average day of each week of its training series.
The server groups the clients with K-means on the profiles, started from the profile means of the groups that K-means finds on the client locations.
Algorithm 1 repeats this until nothing changes; the location groups never change, so one repetition is enough.
The server then trains the quasi-global model `w_Q` on windows cut from the profiles, and every model starts there.

Each round the server updates one model per cluster from its clients' models, then the global model from the cluster models.
Both use the same step, for each parameter tensor on its own (Eqs. 5 to 8):
`w <- w - step_size * (sum(alpha_m * (w - w_m)) + rho * beta * (w - w_Q))`.
`alpha` is the softmax over the received models of their squared distance to `w`, so a farther model weighs more.
`beta` is the softmax over the tensors of their distance to `w_Q`; the paper only says "similarly", the code defines it.

`reference: "code"` follows the authors' code where it differs from the paper.
It uses plain instead of squared distances, and every cluster model restarts at `w_Q` each round instead of keeping its value.
The quasi-global training schedule is only in the code.
Its second learning-rate decay falls on a fractional epoch with the default 150 epochs and never happens; the same rule is kept here.

The full profile is billed even when `shared_ratio` is small, because the clustering reads all of it.
Locations come from the data source and are not billed: the paper's server knows them.
With `clusters: 1` no locations are needed.
`cluster_by: "location"` starts from K-means on the profiles with every center at zero.
All standardized profiles are equally far from zero, so rounding decides those groups, here and in the authors' code.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

import torch
from torch import Tensor
from torch.nn import functional

from kairots.limits import OneOf, Range, check
from kairots.registry import get
from kairots.runtime.contracts import Job, Message, Result
from kairots.runtime.device import execution_device
from kairots.runtime.seeds import derive_seed
from kairots.strategies.Traditional import Traditional

PROFILE = "fedda.profile"
REFERENCES = ("paper", "code")


class FedDA(Traditional):
    GROUP = "Federated"
    TASKS = ("Forecasting",)
    REQUIRES = {
        "learner.name": ("Gradient",),
        "groups": ((),),
        "client_model": (None,),
    }

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FedDA"
        reference: Annotated[str, OneOf(REFERENCES)] = "paper"
        clusters: Annotated[int, Range(low=1)] = 16
        # K-means whose groups are used; it starts from the other one's groups.
        # The code has both, the paper uses the traffic.
        cluster_by: Literal["traffic", "location"] = "traffic"
        # The paper searches -0.3 to 0.3 per dataset.
        rho: Annotated[float, Range(finite=True)] = 0.2
        step_size: Annotated[float, Range(low=0.0, low_open=True)] = 1.0
        # Steps of one day, and days before the calendar's second week starts.
        profile_day_steps: Annotated[int, Range(low=1)] = 24
        first_week_days: Annotated[int, Range(low=1, high=7)] = 7
        # Profile windows the quasi-global model trains on, drawn with replacement;
        # 0 takes every window once.
        shared_ratio: Annotated[float, Range(low=0.0, high=1.0)] = 1.0
        quasi_epochs: Annotated[int, Range(low=1)] = 150
        quasi_batch_size: Annotated[int, Range(low=1)] = 64
        quasi_learning_rate: Annotated[float, Range(low=0.0, low_open=True)] = 0.1
        quasi_momentum: Annotated[float, Range(low=0.0)] = 0.9

        def __post_init__(self) -> None:
            check(self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FedDA.Config = config
        # Bound by `setup`.
        self.experiment: Any = None
        self.locations: Tensor | None = None
        # Server state.
        self.quasi: dict[str, Tensor] = {}
        self.labels: dict[int, int] = {}
        self.cluster_models: dict[int, dict[str, Tensor]] = {}
        self.started = False

    @staticmethod
    def validate(*, experiment: Any) -> None:
        source = get(category="data/sources", name=experiment.data.source.name)
        if experiment.strategy.clusters > 1 and not hasattr(source, "locations"):
            raise ValueError(
                f"FedDA clusters clients by location, and {experiment.data.source.name} "
                "has none; set strategy.clusters to 1 or use a source with locations"
            )
        model = experiment.model
        if model.input_channels != getattr(
            model, "output_channels", model.input_channels
        ):
            raise ValueError("FedDA profiles need the same input and output channels")
        if experiment.lengths()[2]:
            raise ValueError("FedDA profile windows have no offset_length")

    def setup(self, *, experiment: Any) -> None:
        self.experiment = experiment
        if self.config.clusters > 1:
            source = experiment.data.source
            places = get(category="data/sources", name=source.name).locations(
                config=source
            )
            self.locations = torch.tensor(list(places.values()), dtype=torch.float64)

    # Client side.

    def client_update(self, *, worker: Any, job: Job) -> Result:
        if job.operation != PROFILE:
            return super().client_update(worker=worker, job=job)
        data = worker.client_data(client_id=job.client_id)
        windows = data.splits["train"]
        # A window is (input start, target start).
        steps = max(target for _, target in windows) + self.experiment.lengths()[1]
        profile = self.profile(values=torch.as_tensor(data.values[:steps]))
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors={PROFILE: profile},
            ),
            state=job.state,
            metrics={},
            train_samples=len(windows),
        )

    def profile(self, *, values: Tensor) -> Tensor:
        """`[weeks * day_steps, channels]`: each week's mean day, standardized over all weeks."""
        day_steps = self.config.profile_day_steps
        step = torch.arange(len(values))
        week = (step // day_steps + 7 - self.config.first_week_days) // 7
        slot = week * day_steps + step % day_steps
        shape = (int(slot.max()) + 1, values.shape[1])
        total = torch.zeros(shape, dtype=torch.float64).index_add_(
            0, slot, values.double()
        )
        count = torch.bincount(slot, minlength=shape[0])
        seen = count > 0
        mean = total[seen] / count[seen, None]
        deviation = mean.std(0)
        return (
            (mean - mean.mean(0)) / torch.where(deviation > 0, deviation, 1.0)
        ).float()

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """Attention replaces the sample weights, so no count is sent."""
        return {}

    # Server side.

    def prepare_round(self, *, query: Any) -> None:
        if self.quasi:
            return
        profiles = {
            answer.operation_id[1]: answer.uplink.tensors[PROFILE].cpu()
            for answer in query(operation=PROFILE, tensors={})
        }
        if len({profile.shape for profile in profiles.values()}) != 1:
            raise ValueError("FedDA needs training series of equal length")
        self.labels = dict.fromkeys(profiles, 0)
        if self.locations is not None:
            if max(profiles) >= len(self.locations):
                raise ValueError("FedDA needs one location per client")
            traffic = torch.stack([profile.flatten() for profile in profiles.values()])
            labels = self.cluster(
                traffic=traffic.double(), places=self.locations[list(profiles)]
            )
            self.labels = dict(zip(profiles, labels.tolist(), strict=True))
        self.quasi = self.train_quasi(profiles=list(profiles.values()))

    def cluster(self, *, traffic: Tensor, places: Tensor) -> Tensor:
        """Algorithm 1 at its fixed point."""
        first, last = places, traffic
        if self.config.cluster_by == "location":
            first, last = traffic, places
        count = self.config.clusters
        if len(traffic) < count:
            raise ValueError(f"{len(traffic)} clients cannot form {count} clusters")
        labels = kmeans(points=first, centers=first.new_zeros(count, first.shape[1]))
        centers = torch.stack(
            [last[labels == label].mean(0) for label in labels.unique()]
        )
        return kmeans(points=last, centers=centers)

    def train_quasi(self, *, profiles: list[Tensor]) -> dict[str, Tensor]:
        config = self.config
        input_length, output_length, _ = self.experiment.lengths()
        length = input_length + output_length
        if len(profiles[0]) < length:
            raise ValueError(
                f"FedDA profiles hold {len(profiles[0])} steps and one window needs "
                f"{length}"
            )
        seed = derive_seed(
            seed=self.experiment.runtime.seed,
            current_iteration=0,
            client_id=-1,
            operation="fedda-quasi",
        )
        generator = torch.Generator().manual_seed(seed)
        picked = []
        for profile in profiles:
            # [windows, length, channels]
            windows = profile.unfold(0, length, 1).transpose(1, 2)
            if config.shared_ratio > 0:
                count = int(len(windows) * config.shared_ratio)
                windows = windows[
                    torch.randint(len(windows), (count,), generator=generator)
                ]
            picked.append(windows)
        windows = torch.cat(picked)
        if not len(windows):
            raise ValueError("FedDA shared_ratio leaves no profile window")
        device = execution_device(
            policy=self.experiment.runtime.device,
            remote=False,
            num_gpus=self.experiment.runtime.num_gpus,
        )
        windows = windows.to(device)
        # Dropout and initialization draw from the global generators.
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            model = get(category="models", name=self.experiment.model.name)(
                config=self.experiment.model
            ).to(device)
            model.train()
            # positional: the torch.optim learning-rate argument
            optimizer = torch.optim.SGD(
                model.parameters(),
                config.quasi_learning_rate,
                momentum=config.quasi_momentum,
            )
            # official code: MultiStepLR with these float milestones; a fractional
            # one equals no epoch and is skipped.
            decays = (0.5 * config.quasi_epochs, 0.75 * config.quasi_epochs)
            for epoch in range(config.quasi_epochs):
                if epoch in decays:
                    optimizer.param_groups[0]["lr"] *= 0.1
                # official code: batches in order, not shuffled.
                for batch in windows.split(config.quasi_batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    functional.mse_loss(
                        model(batch_x=batch[:, :input_length]),
                        batch[:, input_length:],
                    ).backward()
                    optimizer.step()
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        return super().build_downlink(
            global_params=global_params if self.started else self.quasi,
            client_id=client_id,
        )

    def attend(
        self, *, current: dict[str, Tensor], received: list[dict[str, Tensor]]
    ) -> dict[str, Tensor]:
        """One step of Eq. 8 from `current` toward the received models and `w_Q`."""
        power = 2 if self.config.reference == "paper" else 1
        names = [key for key, value in current.items() if value.is_floating_point()]
        beta = torch.stack(
            [(current[key] - self.quasi[key]).norm() ** power for key in names]
        ).softmax(0)
        result = dict(received[0])
        for weight, key in zip(beta, names, strict=True):
            value = current[key]
            gaps = value - torch.stack([model[key] for model in received])
            alpha = (gaps.flatten(1).norm(dim=1) ** power).softmax(0)
            step = torch.tensordot(alpha, gaps, dims=1)
            step = step + self.config.rho * weight * (value - self.quasi[key])
            result[key] = value - self.config.step_size * step
        return result

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not uplinks:
            raise ValueError("aggregation requires nonempty client uplinks")
        if not self.started:
            global_params, self.started = self.quasi, True
        members: dict[int, list[dict[str, Tensor]]] = {}
        for message in uplinks:
            label = self.labels[int(message.sender.split(":")[1])]
            members.setdefault(label, []).append(message.tensors)
        # official code: a cluster without a sampled client takes no part.
        updated = {
            label: self.attend(
                current=self.cluster_models.get(label, self.quasi), received=models
            )
            for label, models in sorted(members.items())
        }
        # paper vs code: the code never stores the cluster models.
        if self.config.reference == "paper":
            self.cluster_models.update(updated)
        return self.attend(current=global_params, received=list(updated.values()))


def kmeans(*, points: Tensor, centers: Tensor) -> Tensor:
    """Labels of Lloyd's K-means from the given centers, as scikit-learn computes them.

    An empty cluster takes the point farthest from its own center, which leaves its old cluster.
    """
    tolerance = 1e-4 * points.var(0, correction=0).mean()
    labels = torch.full((len(points),), -1)
    for _ in range(300):
        distances = torch.cdist(points, centers).square()
        previous, labels = labels, distances.argmin(1)
        nearest = distances.gather(1, labels[:, None])[:, 0]
        sums = torch.zeros_like(centers).index_add_(0, labels, points)
        counts = torch.bincount(labels, minlength=len(centers))
        empty = (counts == 0).nonzero()[:, 0]
        for cluster, point in zip(
            empty.tolist(), nearest.argsort(descending=True).tolist(), strict=False
        ):
            sums[labels[point]] -= points[point]
            counts[labels[point]] -= 1
            sums[cluster], counts[cluster] = points[point], 1
        moved = sums / counts.clamp_min(1)[:, None]
        shift = (moved - centers).square().sum()
        centers = moved
        if torch.equal(labels, previous):
            return labels
        if shift <= tolerance:
            break
    return torch.cdist(points, centers).argmin(1)
