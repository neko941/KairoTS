"""Worker dispatches resolved strategy clients and component implementations."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice
from typing import Any

import torch
from torch import Tensor

from kairots.config.schema import Experiment
from kairots.data.contracts import ClientRecord
from kairots.registry import get, info, restore
from kairots.runtime.contracts import (
    ClientState,
    Job,
    Message,
    Result,
    TrainingBatch,
    TrainingExample,
)
from kairots.runtime.device import (
    execution_device,
    move_module,
    splits_batches,
    synchronize,
)
from kairots.runtime.seeds import configure_determinism
from kairots.strategies.base import Strategy


@dataclass(kw_only=True)
class ClientData:
    values: Tensor
    # (start, target) rows for series; (sample, label) for panel data.
    splits: dict[str, list[tuple[int, int]]]


class Batches:
    """Training batches gathered again on every pass instead of held in memory.
    Each pass replays the job's generator from one saved state, so every pass (epoch) yields the same batches."""

    def __init__(
        self,
        *,
        stream: Callable[..., Iterator[TrainingExample]],
        state: Tensor,
        length: int,
    ) -> None:
        self.stream = stream
        self.state = state
        self.length = length
        self.sample_count = 0

    def __iter__(self) -> Iterator[TrainingExample]:
        generator = torch.Generator()
        generator.set_state(self.state)

        def batches() -> Iterator[TrainingExample]:
            self.sample_count = 0
            for batch in islice(self.stream(generator=generator), self.length):
                self.sample_count += len(batch[1])
                yield batch

        return batches()

    def __len__(self) -> int:
        return self.length


def _sample_windows(
    *,
    windows: list[tuple[int, int]],
    batch_size: int,
    batches_per_epoch: int,
    generator: torch.Generator,
) -> list[tuple[int, int]]:
    if not windows:
        raise ValueError("cannot sample training windows from an empty split")
    indices = torch.randint(
        len(windows), (batch_size * batches_per_epoch,), generator=generator
    ).tolist()
    return [windows[index] for index in indices]


class Worker:
    # shortcut: eight warm clients per worker; make this configurable if measured
    # workloads need a larger resident set.
    CLIENT_DATA_CACHE_LIMIT = 8

    def __init__(
        self,
        *,
        experiment: Experiment,
        strategy: Any,
        task: Any,
        learner_type: Any,
        loss_function: Any,
        view: Any,
        registered: dict[str, dict[str, type]] | None = None,
    ) -> None:
        # Classes registered in the driver (a script's own model) for a worker process.
        restore(classes=registered or {})
        self.experiment = experiment
        self.strategy = strategy
        self.task = task
        self.learner_type = learner_type
        self.loss_function = loss_function
        self.view = view
        self.model_types: dict[str, Any] = {}
        for member in experiment.groups or (experiment,):
            name = member.model.name
            if name not in self.model_types:
                self.model_types[name] = get(category="models", name=name)
        self.augmentation = self._augmentation(experiment=experiment)
        # Each client group's task, view and augmentation (its own channels).
        self.members: dict[int, tuple[Any, Any, Any]] = {}
        self.records: dict[int, ClientRecord] = {}
        self.clients: OrderedDict[int, ClientData] = OrderedDict()
        configure_determinism(deterministic=experiment.runtime.deterministic)

    @staticmethod
    def _augmentation(*, experiment: Experiment) -> Any:
        augmentation = experiment.data.augmentation
        if augmentation is None:
            return None
        return get(category="augmentations", name=augmentation.name)(
            config=augmentation
        )

    def components(self, *, client_id: int) -> tuple[Any, Any, Any]:
        """(task, view, augmentation) of the client's group."""
        if not self.experiment.groups:
            return self.task, self.view, self.augmentation
        group = self.records[client_id].group
        if group not in self.members:
            experiment = self.experiment.member(group=group)
            self.members[group] = (
                get(category="tasks", name=experiment.task.name)(
                    config=experiment.task
                ),
                get(category="data/views", name=experiment.data.view.name)(
                    config=experiment.data.view
                ),
                self._augmentation(experiment=experiment),
            )
        return self.members[group]

    def cache_client(self, *, client_id: int, data: ClientRecord) -> None:
        self.records[client_id] = data

    def client_experiment(self, *, client_id: int) -> Experiment:
        """The experiment of the client's group."""
        return self.experiment.member(group=self.records[client_id].group)

    def client_data(self, *, client_id: int) -> ClientData:
        """Read from storage on a miss and retain only the eight most recent clients."""
        if client_id in self.clients:
            self.clients.move_to_end(client_id)
            return self.clients[client_id]
        record = self.records[client_id]
        store = get(category="data/stores", name=record.store)
        values, splits = store.load(record=record)
        self.clients[client_id] = ClientData(values=values, splits=splits)
        if len(self.clients) > self.CLIENT_DATA_CACHE_LIMIT:
            self.clients.popitem(last=False)
        return self.clients[client_id]

    @staticmethod
    def _cpu_state(*, value: Any) -> Any:
        if isinstance(value, Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: Worker._cpu_state(value=item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(Worker._cpu_state(value=item) for item in value)
        return value

    def execute(
        self, *, job: Job, broadcast: dict[str, Tensor] | None = None
    ) -> Result:
        started = time.perf_counter()
        if broadcast is not None:
            job.downlink.tensors = {**broadcast, **job.downlink.tensors}
        if job.operation == "finetune":
            # Every parameter trains, whatever the strategy freezes in its rounds.
            result = self.update(job=job, client=Strategy.Client())
        else:
            result = self.strategy.client_update(worker=self, job=job)
        result.timing["worker_seconds"] = time.perf_counter() - started
        return result

    def device(self) -> torch.device:
        config = self.experiment.runtime
        return execution_device(
            policy=config.device,
            remote=info(category="runtime/executors", name=config.name).get(
                "REMOTE", False
            ),
            num_gpus=config.num_gpus,
        )

    def training(self) -> Any:
        """The experiment's training schedule."""
        config = self.experiment.training
        training_type = get(
            category="training", name=config.name if config is not None else "Offline"
        )
        return training_type(config=config or training_type.Config())

    def due_windows(
        self, *, client_id: int, current_iteration: int
    ) -> list[tuple[int, int]]:
        """The client's windows a stream brings this round; none without a stream."""
        training = self.training()
        # A user's own schedule may not have this method.
        if not hasattr(training, "arriving"):
            return []
        return training.arriving(
            windows=self.client_data(client_id=client_id).splits["train"],
            current_iteration=current_iteration,
        )

    def stream_errors(
        self,
        *,
        client_id: int,
        parameters: dict[str, Tensor],
        windows: list[tuple[int, int]],
    ) -> dict[str, float]:
        """Forecast errors of `parameters` on `windows`, in the data's own units."""
        experiment = self.client_experiment(client_id=client_id)
        task, view, _ = self.components(client_id=client_id)
        record = self.records[client_id]
        columns = task.target_index
        scale = torch.tensor(record.scale)[columns]
        input_length, output_length, offset_length = experiment.lengths()
        device = self.device()
        # Building the model must not move the update's random stream.
        with torch.random.fork_rng(devices=[]):
            model = self.model_types[experiment.model.name](config=experiment.model)
        model.load_state_dict(parameters)
        model = move_module(module=model, device=device).eval()
        errors = []
        with torch.no_grad():
            for batch_x, batch_y in view.batches(
                values=self.client_data(client_id=client_id).values,
                windows=windows,
                input_length=input_length,
                output_length=output_length,
                offset_length=offset_length,
                batch_size=experiment.data.source.batch_size,
                shuffle=False,
                generator=torch.Generator(),
            ):
                batch_x, batch_y = task.prepare(
                    batch_x=batch_x, batch_y=batch_y, output_length=output_length
                )
                prediction = model(batch_x=batch_x.to(device)).cpu()
                if prediction.shape != batch_y.shape:
                    raise ValueError("a stream needs one point forecast per target")
                errors.append(((prediction - batch_y) * scale).flatten(1))
        error = torch.cat(errors)
        squared = error.square().mean(1)
        return {
            "stream_rmse": float(squared.sqrt().mean()),
            "stream_mae": float(error.abs().mean()),
            "stream_mse": float(squared.mean()),
        }

    def update(
        self,
        *,
        job: Job,
        client: Any,
        client_ids: list[int] | None = None,
        model_config: Any = None,
        windows: list[Any] | None = None,
    ) -> Result:
        """Fit on `client_ids`' train windows (default: the job's client).
        `windows` replaces the training schedule's choice for a single client.
        `model_config` replaces the group's model config (a width-shrunk HeteroFL submodel)."""
        client_ids = client_ids or [job.client_id]
        if job.operation not in ("fit", "finetune") or any(
            member_id not in self.records for member_id in client_ids
        ):
            raise ValueError(f"unsupported or uncached client job: {job.client_id}")
        experiment = self.client_experiment(client_id=job.client_id)
        if any(
            self.client_experiment(client_id=member_id).lengths()
            != experiment.lengths()
            for member_id in client_ids
        ):
            raise ValueError("pooled clients need the same window lengths")
        config = self.experiment.runtime
        device = self.device()
        torch.manual_seed(job.seed)
        model = move_module(
            module=self.model_types[experiment.model.name](
                config=model_config or experiment.model
            ),
            device=device,
        )
        # The model a client starts the round from; proximal terms anchor on it.
        start = {**job.downlink.tensors, **job.state.model_state}
        model.load_state_dict(start)
        metrics: dict[str, float] = {}
        due = (
            self.due_windows(
                client_id=job.client_id, current_iteration=job.operation_id[0]
            )
            if job.operation == "fit"
            else []
        )
        if due:
            if len(client_ids) != 1:
                raise ValueError("a stream needs one training client per update")
            metrics = self.stream_errors(
                client_id=job.client_id, parameters=start, windows=due
            )
        learner_config = self.experiment.learner
        learner = (
            self.learner_type(config=learner_config, parallel=True)
            if splits_batches(runtime=config)
            and info(category="learners", name=learner_config.name).get("PARALLEL")
            else self.learner_type(config=learner_config)
        )
        optimizer = client.build_optimizer(learner=learner, model=model)
        reset_optimizer = (
            job.operation == "fit"
            and self.experiment.strategy.reset_optimizer_each_round
        )
        optimizer_state = job.state.optimizer_state
        if optimizer_state:
            # Keep parameter groups so a run-span scheduler retains its learning rate.
            if reset_optimizer:
                optimizer_state = {**optimizer_state, "state": {}}
            optimizer.load_state_dict(optimizer_state)
        input_length, output_length, offset_length = experiment.lengths()
        task, view, augmentation = self.components(client_id=job.client_id)
        batch_size = experiment.data.source.batch_size
        batches_per_epoch = (
            job.local_steps
            if job.local_steps is not None
            else experiment.learner.batches_per_epoch
        )
        if batches_per_epoch is not None and len(client_ids) != 1:
            raise ValueError("learner.batches_per_epoch requires one training client")

        timing = {"data_seconds": 0.0}
        stream_timing = {"data_seconds": 0.0}
        data_started = time.perf_counter()
        train_windows = {
            member_id: self.client_data(client_id=member_id).splits["train"]
            for member_id in client_ids
        }
        training = self.training()
        for member_id, member_windows in train_windows.items():
            selected = windows or training.select(
                windows=member_windows,
                current_iteration=job.operation_id[0],
                iterations=experiment.strategy.iterations,
                num_classes=getattr(experiment.data.source, "num_classes", None),
                state=job.state,
                seed=experiment.runtime.seed + job.client_id,
            )
            if not set(selected).issubset(member_windows):
                raise ValueError(
                    f"training schedule selected windows outside client "
                    f"{member_id}'s train split"
                )
            train_windows[member_id] = selected
        timing["data_seconds"] += time.perf_counter() - data_started

        def stream(
            *, generator: torch.Generator
        ) -> Iterator[tuple[Tensor, Tensor] | TrainingBatch]:
            def client_batches() -> Iterator[tuple[Tensor, Tensor]]:
                for member_id in client_ids:
                    chosen = train_windows[member_id]
                    if batches_per_epoch is not None:
                        chosen = _sample_windows(
                            windows=chosen,
                            batch_size=batch_size,
                            batches_per_epoch=batches_per_epoch,
                            generator=generator,
                        )
                    yield from view.batches(
                        values=self.client_data(client_id=member_id).values,
                        windows=chosen,
                        input_length=input_length,
                        output_length=output_length,
                        offset_length=offset_length,
                        batch_size=batch_size,
                        shuffle=batches_per_epoch is None
                        and not getattr(experiment.learner, "chronological", False),
                        generator=generator,
                    )

            gathered: Any = client_batches()
            if len(client_ids) > 1 and not getattr(
                experiment.learner, "chronological", False
            ):
                # Pooled training shuffles whole batches, each from one client, so
                # it holds one pass's batches; mix windows across clients if batch
                # composition matters.
                gathered = list(gathered)
                order = torch.randperm(len(gathered), generator=generator).tolist()
                gathered = [gathered[index] for index in order]
            for batch_x, batch_y in gathered:
                secondary_target = None
                mixing = None
                apply_batch = getattr(augmentation, "apply_batch", None)
                if apply_batch is not None:
                    prepared_x, prepared_y = task.prepare(
                        batch_x=batch_x,
                        batch_y=batch_y,
                        output_length=output_length,
                        generator=generator,
                    )
                    prepared_x, prepared_y, secondary_target, mixing = apply_batch(
                        batch_x=prepared_x,
                        batch_y=prepared_y,
                        generator=generator,
                    )
                    yield TrainingBatch(
                        batch_x=prepared_x,
                        batch_y=prepared_y,
                        target_b=secondary_target,
                        mixing=mixing,
                    )
                    continue
                elif augmentation is not None:
                    # Input-only transforms leave targets and training masks alone.
                    batch_x = augmentation.apply(batch_x=batch_x, generator=generator)
                prepared_x, prepared_y = task.prepare(
                    batch_x=batch_x,
                    batch_y=batch_y,
                    output_length=output_length,
                    generator=generator,
                )
                yield prepared_x, prepared_y

        def timed_stream(
            *, generator: torch.Generator
        ) -> Iterator[tuple[Tensor, Tensor] | TrainingBatch]:
            iterator = stream(generator=generator)
            while True:
                started = time.perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration:
                    return
                stream_timing["data_seconds"] += time.perf_counter() - started
                yield batch

        batch_count = sum(
            math.ceil(len(train_windows[member_id]) / batch_size)
            for member_id in client_ids
        )
        if job.local_steps is not None:
            batch_count = job.local_steps
        elif self.experiment.learner.batches_per_epoch is not None:
            batch_count = min(batch_count, self.experiment.learner.batches_per_epoch)
        if job.local_steps is not None and job.local_steps < 1:
            raise ValueError("job.local_steps must be >= 1")
        batches = Batches(
            stream=timed_stream,
            state=torch.Generator().manual_seed(job.seed).get_state(),
            length=batch_count,
        )
        epochs = (
            1
            if job.local_steps is not None
            else getattr(self.experiment.evaluation, "finetune_epochs", 0)
            if job.operation == "finetune"
            else self.experiment.learner.epochs
        )
        # A run-span schedule steps once per client update and resumes from the
        # client's state; a round-span one restarts every update and steps after
        # every optimizer step of it.
        per_round = getattr(self.experiment.scheduler, "span", "run") == "round"
        if optimizer is not None and per_round:
            # A loaded optimizer carries the previous update's annealed rate.
            for group in optimizer.param_groups:
                group["lr"] = group.get("initial_lr", group["lr"])
        scheduler_type = get(category="schedulers", name=self.experiment.scheduler.name)
        step_per_batch = getattr(scheduler_type, "STEP_PER_BATCH", False)
        scheduler = (
            None
            if optimizer is None
            else scheduler_type(config=self.experiment.scheduler).build(
                optimizer=optimizer,
                iterations=(
                    self.experiment.strategy.iterations * epochs * len(batches)
                    if step_per_batch
                    else epochs * len(batches)
                    if per_round
                    else self.experiment.strategy.iterations
                ),
            )
        )
        # A learning-rate finder (OneCycle `find_rate`) runs once, before a run's first step.
        find = getattr(scheduler, "find", None)
        if (
            find is not None
            and job.operation == "fit"
            and not job.state.scheduler_state
        ):
            find(
                model=model,
                batches=batches,
                train_step=lambda batch: learner.fit_epoch(
                    model=model,
                    optimizer=optimizer,
                    batches=(batch,),
                    device=device,
                    loss_function=self.loss_function,
                    regularizer=lambda: 0.0,
                ),
            )
        if (
            optimizer is not None
            and scheduler is not None
            and (per_round or step_per_batch)
        ):
            optimizer.register_step_post_hook(lambda *_: scheduler.step())
        if (
            scheduler is not None
            and optimizer is not None
            and not per_round
            and job.state.scheduler_state
        ):
            scheduler.load_state_dict(job.state.scheduler_state)
            for group, rate in zip(
                optimizer.param_groups, scheduler.get_last_lr(), strict=True
            ):
                group["lr"] = rate
        fit_started = time.perf_counter()
        train_loss = client.fit(
            learner=learner,
            model=model,
            optimizer=optimizer,
            batches=batches,
            epochs=epochs,
            device=device,
            loss_function=self.loss_function,
            reference_parameters=start,
        )
        synchronize(device=device)
        fit_seconds = time.perf_counter() - fit_started
        # One step per client update, so a client that skips rounds lags
        # the global schedule; step by current_iteration if that matters.
        if scheduler is not None and not per_round and not step_per_batch:
            if getattr(scheduler_type, "STEPS_ON_LOSS", False):
                scheduler.step(train_loss)
            else:
                scheduler.step()
        training.commit(state=job.state)
        uplink, kept = self.strategy.split_state(
            parameters={
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        )
        return Result(
            operation_id=job.operation_id,
            # The reply goes back the way the downlink came.
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors=uplink,
                scalars=self.strategy.uplink_scalars(
                    tensors=uplink, train_samples=batches.sample_count
                ),
            ),
            state=ClientState(
                version=job.state.version + 1,
                optimizer_state=(
                    {}
                    if optimizer is None
                    else self._cpu_state(value=optimizer.state_dict())
                ),
                scheduler_state=(
                    {} if scheduler is None or per_round else scheduler.state_dict()
                ),
                model_state=kept,
                extra={**job.state.extra, **client.state_extra()},
            ),
            metrics={"train_loss": train_loss, **metrics},
            train_samples=batches.sample_count,
            timing={
                "data_seconds": timing["data_seconds"] + stream_timing["data_seconds"],
                "fit_seconds": max(0.0, fit_seconds - stream_timing["data_seconds"]),
                # On a GPU, the peak memory this worker's process has allocated there,
                # so clients.jsonl shows which jobs trained on CUDA.
                **(
                    {
                        "cuda_memory_bytes": float(
                            torch.cuda.max_memory_allocated(device)
                        )
                    }
                    if device.type == "cuda"
                    else {}
                ),
            },
        )
