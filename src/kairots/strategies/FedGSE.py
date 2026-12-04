"""Select trainable neurons for each client using gradient magnitude.

Title: FedGSE: Gradient-Based Submodel Extraction for Resource-Constrained Federated Learning
Authors: Chen et al.
Venue: IEEE Transactions on Mobile Computing, 2026
DOI: 10.1109/TMC.2025.3647623
Preprint: openreview:ZltAP7Q4g4
Code: none
ID: 186403
Family: Heterogeneous > PartialTraining > Masked
Tasks: Classification

FedGSE: gradient-based sub-model extraction, Chen et al., IEEE TMC 2026 (doi:10.1109/TMC.2025.3647623).

Each client receives the elementwise product of global parameters and the neuron mask (Sec. IV.C and gray area, user decision 2026-12-03).
The Masked client trains the full-shape masked model and uploads only the selected parameter positions (Sec. IV.C–D).
The server keeps, for each client, the positions of every width with the largest neuron gradients (Sec. IV.C, Eq. 4, Algorithm 3).
A neuron's gradient is the absolute value, per output position, of the loss gradient summed over the similar data, summed over positions (Eq. 4).
The public data is the "clients upload partial data" option (Sec. IV.A).
Each client contributes `public_ratio` of its train windows before round 0 (1%, Sec. VI.A and Algorithm 4).
Each round the server draws `similar` samples (128, Table III) from it and labels them for the client (Sec. IV.B).
`CSL` (FedGSE(1)) labels them with the client's last uploaded sub-model; `SPL` (FedGSE(2)) keeps those it predicts correctly.
The server averages sample-weighted per element; a client not holding an element (or masking its label's row) contributes the global value (Sec. IV.D, Fig. 3).
Defaults follow Sec. VI.A: rates 1 to 1/16 drawn uniformly each round, the Scaler on, and 10% participation.

Each convolutional layer has its own neuron scores (Sec. IV.C, Eq. 4 and Algorithm 3).
Before a client's first upload, the global model labels and scores the samples (gray area, user decision 2026-12-03).

Static batch normalization and the training-only convolution Scaler follow Sec. VI.B.
The Scaler factor is 1/r^(p-1) with configurable p defaulting to 2 (gray area, user decision 2026-12-03).
Masked Cross-Entropy is enabled by default (Sec. VI.B).

Not implemented: the synthetic and analogous public data options.
"""

import math
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.models.CNN import CNN
from kairots.runtime.contracts import Job, Message, Result
from kairots.runtime.device import execution_device
from kairots.runtime.seeds import derive_seed
from kairots.strategies.Masked import Masked
from kairots.strategies.PartialTraining import STATISTICS, PartialTraining

PUBLIC_X = "fedgse.public_x"
PUBLIC_Y = "fedgse.public_y"
PUBLIC_DATA = "fedgse.public_data"
MASK_PREFIX = "fedgse.mask."


class FedGSE(Masked):
    GROUP = "Federated"
    TASKS = ("Classification",)
    MODELS = ("CNN",)

    @dataclass(kw_only=True)
    class Config(PartialTraining.WidthConfig):
        name: str = "FedGSE"
        labels: Literal["CSL", "SPL"] = "CSL"
        public_ratio: float = 0.01
        similar: int = 128
        join_ratio: float = 0.1
        p: float = 2.0

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.labels not in ("CSL", "SPL"):
                raise ValueError("labels is CSL or SPL")
            if not 0 < self.public_ratio <= 1 or self.similar < 1:
                raise ValueError("public_ratio lies in (0, 1] and similar is positive")
            if not math.isfinite(self.p):
                raise ValueError("FedGSE Scaler exponent p must be finite")

    @dataclass(kw_only=True)
    class Client(Masked.Client):
        static_norm: bool

        def fit(self, *, model: Any, **arguments: Any) -> float:
            norms = [block.norm for block in model.blocks] if self.static_norm else []
            tracked = [norm.track_running_stats for norm in norms]
            for norm in norms:
                norm.track_running_stats = False
            try:
                return super().fit(model=model, **arguments)
            finally:
                for norm, original in zip(norms, tracked, strict=True):
                    norm.track_running_stats = original

    def __init__(self, *, config: Config) -> None:
        self.config: FedGSE.Config = config
        self.rates = {}
        self.fixed = {}
        self.positions: dict[int, dict[str, tuple[Tensor, ...]]] = {}
        self.pool: dict[int, tuple[Tensor, Tensor]] = {}
        self.history: dict[int, dict[str, Tensor]] = {}
        self.scores: dict[int, dict[str, Tensor]] = {}
        self.seed = 0
        self.current_iteration = 0

    def setup(self, *, experiment: Any) -> None:
        self.model_config = experiment.model
        with torch.device("meta"):
            self.layout_model = CNN(config=self.model_config)
        self.seed = experiment.runtime.seed
        self.device = execution_device(
            policy=experiment.runtime.device,
            remote=False,
            num_gpus=experiment.runtime.num_gpus,
        )

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        self.current_iteration = current_iteration
        return self.select_width_clients(
            config=self.config,
            client_ids=client_ids,
            current_iteration=current_iteration,
            seed=seed,
        )

    # Client side.

    def uplink_scalars(
        self, *, tensors: dict[str, Tensor], train_samples: int
    ) -> dict[str, float]:
        """The sample count that weights the average (Sec. IV.D)."""
        return {"train_samples": float(train_samples)}

    def client_update(self, *, worker: Any, job: Job) -> Result:
        if job.operation == STATISTICS:
            return self.statistics(worker=worker, job=job, by_batch=True)
        if job.operation == PUBLIC_DATA:
            return self._public_data(worker=worker, job=job)
        config = worker.client_experiment(client_id=job.client_id).model
        rate = job.downlink.scalars["model_rate"]
        masks, tensors = {}, {}
        for name, tensor in job.downlink.tensors.items():
            if name.startswith(MASK_PREFIX):
                masks[name.removeprefix(MASK_PREFIX)] = tensor
            else:
                tensors[name] = tensor
        labels = self.labels(worker=worker, job=job) if self.config.mask else ()
        with torch.device("meta"):
            layout_model = CNN(config=config)
        positions = self._positions(model=layout_model, channels=masks)
        result = worker.update(
            job=replace(
                job,
                state=replace(job.state, optimizer_state={}),
                downlink=replace(job.downlink, tensors=tensors),
            ),
            client=self.Client(
                client_id=job.client_id,
                rate=rate ** (self.config.p - 1),
                scaled=(
                    tuple(
                        f"blocks.{index}.convolution"
                        for index in range(len(config.hidden_sizes))
                    )
                    if self.config.scale
                    else ()
                ),
                labels=labels,
                positions=positions,
                static_norm=self.config.static_norm,
            ),
            model_config=config,
        )
        uplink = dict(result.uplink.tensors)
        self.mask_classifier(tensors=uplink, config=config, labels=labels)
        return replace(
            result,
            state=replace(result.state, optimizer_state={}),
            uplink=replace(
                result.uplink, tensors=self.pack(tensors=uplink, positions=positions)
            ),
        )

    def _public_data(self, *, worker: Any, job: Job) -> Result:
        data = worker.client_data(client_id=job.client_id)
        windows = list(data.splits["train"])
        _, view, _ = worker.components(client_id=job.client_id)
        generator = torch.Generator().manual_seed(job.seed)
        quota = self.config.public_ratio * len(windows)
        # Round without bias so small clients do not inflate the public-data fraction.
        count = int(quota + torch.rand((), generator=generator).item())
        if count == 0:
            return Result(
                operation_id=job.operation_id,
                uplink=Message(sender=f"client:{job.client_id}", receiver="server"),
                state=job.state,
                metrics={},
                train_samples=0,
            )
        picked = torch.randperm(len(windows), generator=generator)[:count].tolist()
        input_length, output_length, offset_length = worker.client_experiment(
            client_id=job.client_id
        ).lengths()
        samples_x, samples_y = next(
            iter(
                view.batches(
                    values=data.values,
                    windows=[windows[index] for index in sorted(picked)],
                    input_length=input_length,
                    output_length=output_length,
                    offset_length=offset_length,
                    batch_size=count,
                    shuffle=False,
                    generator=generator,
                )
            )
        )
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=f"client:{job.client_id}",
                receiver="server",
                tensors={PUBLIC_X: samples_x, PUBLIC_Y: samples_y},
            ),
            state=job.state,
            metrics={},
            train_samples=count,
        )

    # Server side.

    def refresh(
        self, *, global_params: dict[str, Tensor], query: Any, by_batch: bool = True
    ) -> dict[str, Tensor]:
        """Merge batch averages as one cumulative pass over the client batches (Sec. VI.B)."""
        return super().refresh(
            global_params=global_params, query=query, by_batch=by_batch
        )

    def prepare_round(self, *, query: Any) -> None:
        if self.pool:
            return
        self.pool = {
            answer.operation_id[1]: (
                answer.uplink.tensors[PUBLIC_X].cpu(),
                answer.uplink.tensors[PUBLIC_Y].cpu(),
            )
            for answer in query(operation=PUBLIC_DATA, tensors={})
            if answer.train_samples
        }

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        self.scores[client_id] = self._scores(
            global_params=global_params, client_id=client_id
        )
        rate = self.rates[client_id]
        channels = {}
        for index, width in enumerate(self.model_config.hidden_sizes):
            channels[f"hidden/{index}"] = self.indices(
                field=f"hidden/{index}",
                width=width,
                keep=math.ceil(rate * width),
                client_id=client_id,
            )
        positions = self._positions(model=self.layout_model, channels=channels)
        self.positions[client_id] = positions
        tensors = {
            name: self.masked(value=value, where=positions[name])
            if name in positions
            else value
            for name, value in global_params.items()
        }
        tensors.update(
            {f"{MASK_PREFIX}{field}": indices for field, indices in channels.items()}
        )
        return Message(
            sender="server",
            receiver=f"client:{client_id}",
            tensors=tensors,
            scalars={"model_rate": rate},
        )

    @staticmethod
    def _positions(
        *, model: CNN, channels: dict[str, Tensor]
    ) -> dict[str, tuple[Tensor, ...]]:
        positions = {}
        for name, value in model.state_dict().items():
            layout = model.width_layout(name=name)
            if all(
                len(channels[field]) == width for _, _, field, width in layout.values()
            ):
                continue
            positions[name] = torch.meshgrid(
                *(
                    channels[layout[axis][2]] if axis in layout else torch.arange(size)
                    for axis, size in enumerate(value.shape)
                ),
                indexing="ij",
            )
        return positions

    def indices(self, *, field: str, width: int, keep: int, client_id: int) -> Tensor:
        """The `keep` positions with the largest neuron gradients (Algorithm 3)."""
        score = self.scores[client_id][field]
        return torch.sort(torch.topk(score, keep).indices).values

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """w = sum_n P_n w_n with P_n = D_n / sum D, w_n the global value where n holds nothing (Fig. 3)."""
        models = []
        for message in uplinks:
            client_id = int(message.sender.split(":")[1])
            tensors = dict(message.tensors)
            # Rows not held under the label mask predict a zero logit.
            history = self.history[client_id] = {}
            positions = self.positions[client_id]
            for name, tensor in tensors.items():
                clean = tensor.detach().cpu().nan_to_num(0.0)
                if name in positions:
                    expanded = torch.zeros_like(global_params[name])
                    expanded[positions[name]] = clean
                    clean = expanded
                history[name] = clean
            models.append((client_id, message.scalars["train_samples"], tensors))
        total = sum(samples for _, samples, _ in models)
        merged = {}
        for name, value in global_params.items():
            if not value.is_floating_point():
                merged[name] = value
                continue
            result = value.clone()
            for client_id, samples, tensors in models:
                if name not in tensors:
                    continue
                tensor = tensors[name].to(value)
                where = self.positions[client_id].get(name)
                if where is None:
                    result += samples / total * (tensor - value).nan_to_num(0.0)
                    continue
                result.index_put_(
                    where,
                    samples / total * (tensor - value[where]).nan_to_num(0.0),
                    accumulate=True,
                )
            merged[name] = result
        return merged

    def _module(self, *, config: Any, state: dict[str, Tensor]) -> CNN:
        module = CNN(config=config)
        module.load_state_dict(state)
        module.to(self.device).eval()
        return module

    def _similar(
        self, *, client_id: int, global_model: nn.Module
    ) -> tuple[Tensor, Tensor]:
        """`similar` samples drawn from the public data, labelled for this client (Algorithms 1 and 2)."""
        available = sum(len(samples) for samples, _ in self.pool.values())
        if available < self.config.similar:
            raise ValueError(
                f"FedGSE requires {self.config.similar} public samples, but the pool "
                f"contains {available}; the paper gives no rule for a smaller pool"
            )
        samples_x = torch.cat([public[0] for public in self.pool.values()])
        samples_y = torch.cat([public[1] for public in self.pool.values()])
        draw = torch.Generator().manual_seed(
            derive_seed(
                seed=self.seed,
                current_iteration=self.current_iteration,
                client_id=client_id,
                operation="similar",
            )
        )
        picked = torch.randperm(len(samples_x), generator=draw)[: self.config.similar]
        samples_x, samples_y = (
            samples_x[picked].to(self.device),
            samples_y[picked].to(self.device),
        )
        labeler = global_model
        if client_id in self.history:
            labeler = self._module(
                config=self.model_config, state=self.history[client_id]
            )
        with torch.no_grad():
            predicted = labeler(batch_x=samples_x)
        if self.config.labels == "CSL":
            return samples_x, predicted.argmax(-1)
        correct = predicted.argmax(-1) == samples_y
        if not correct.any():
            raise ValueError(
                f"FedGSE SPL retained no public samples for client {client_id}; "
                "the paper gives no mask-selection rule for an empty selection"
            )
        return samples_x[correct], samples_y[correct]

    def _scores(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> dict[str, Tensor]:
        """Eq. 4 per width: |sum over samples of dLoss/dh| summed over positions and layers."""
        model = self._module(config=self.model_config, state=global_params)
        samples_x, samples_y = self._similar(client_id=client_id, global_model=model)
        outputs: dict[str, Tensor] = {}

        def keep(*, name: str) -> Any:
            def hook(  # positional: forward-hook signature.
                module: nn.Module, arguments: Any, output: Tensor
            ) -> None:
                output.retain_grad()
                outputs[name] = output

            return hook

        handles = [
            module.register_forward_hook(keep(name=name))
            for name, module in model.named_modules()
            if isinstance(module, nn.Conv2d)
        ]
        try:
            predicted = model(batch_x=samples_x)
            loss = functional.cross_entropy(predicted, samples_y, reduction="sum")
            loss.backward()
        finally:
            for handle in handles:
                handle.remove()
        scores: dict[str, Tensor] = {}
        for name, output in outputs.items():
            if output.grad is None:
                continue
            _, _, field, _ = model.width_layout(name=f"{name}.weight")[0]
            scores[field] = output.grad.sum(0).abs().sum((1, 2)).cpu()
        return scores
