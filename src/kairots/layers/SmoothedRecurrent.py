"""ES-RNN's machinery: per-series exponential smoothing, dilated LSTM blocks and their training, shared by ESRNN and ESRNNBatched.

The models' docstrings (models/ESRNN.py) describe the method and its source, the M4 submission's C++ code.
`SmoothedRecurrent` is the model both inherit: it fits every series from the windows and looks forecasts up by series.
`run_job` trains one independent run; `check_settings` holds the checks that relate a config's fields.
A config may also name `training_device` and `batch_loss` (ESRNNBatched); without them a run trains on the CPU and sums its series' losses, as the code does."""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from kairots.layers.FittedSeries import (
    Series,
    carry_index,
    collect,
    lookup,
    pack_keys,
)
from kairots.models.base import Model

# DyNet's Adam: betas and epsilon of the submission's AdamTrainer calls.
ADAM_BETAS = (0.9, 0.999)
ADAM_EPSILON = 1e-6
# Per-series parameters start at 0.5 (ParameterCollection::add_parameters({1}, 0.5)).
SERIES_START = 0.5
# A net left with no series gets this share of all series, drawn at random.
REFILL_SHARE = 0.5


def check_settings(*, config: Any) -> None:
    """The checks that relate several fields of an ES-RNN config."""
    owner = type(config).__qualname__.removesuffix(".Config")
    if len(config.season_lengths) > 2 or any(
        period < 2 for period in config.season_lengths
    ):
        raise ValueError(f"{owner} takes up to two seasonal periods, each >= 2")
    if config.input_channels != 1 + config.categories:
        raise ValueError(
            f"{owner} reads the series and then its one-hot category channels: "
            "input_channels must be 1 + categories"
        )
    if config.max_length is not None and config.max_length != config.input_length:
        raise ValueError(f"{owner} max_length must equal input_length (or be null)")
    if not config.dilations or any(not block for block in config.dilations):
        raise ValueError(f"{owner} dilations need at least one non-empty block")
    if any(step < 1 for block in config.dilations for step in block):
        raise ValueError(f"{owner} dilations must be >= 1")
    if config.training_epochs <= config.averaged_epochs:
        raise ValueError(
            f"{owner} needs more training_epochs than averaged_epochs >= 1"
        )
    if config.ensemble == "simple" and config.chunks < 1:
        raise ValueError(f"{owner} chunks must be >= 1")
    if config.ensemble == "specialists" and not 1 <= config.top <= config.nets:
        raise ValueError(f"{owner} top must lie in [1, nets]")


class SmoothedRecurrent(Model):
    """The ES-RNN model: it trains every run on the series behind the windows and keeps their averaged forecasts."""

    def __init__(self, *, config: Any) -> None:
        super().__init__(config=config)
        # Series keys (layers/FittedSeries.py) and their averaged forecasts.
        self.register_buffer("keys", torch.empty(0, 20, dtype=torch.uint8))
        # The key index of `keys`, kept between lookups (layers/FittedSeries.py).
        self.lookup_cache: dict[str, Any] = {}
        self.register_buffer("forecasts", torch.empty(0, config.output_length))

    def _load_from_state_dict(  # positional: PyTorch state loading hook.
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        before = self.keys
        for name in ("keys", "forecasts"):
            if prefix + name in state_dict:
                setattr(self, name, torch.empty_like(state_dict[prefix + name]))
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        carry_index(cache=self.lookup_cache, before=before, after=self.keys)

    def fit_batches(self, *, batches: list[tuple[Tensor, Tensor]]) -> float:
        """Train every run on the series behind these windows and keep their averaged forecasts."""
        items = collect(batches=batches, keep=self.config.input_length)
        if not items:
            raise ValueError(f"{type(self).__name__} received no training series")
        if any((item.values <= 0).any() for item in items):
            raise ValueError(
                f"{type(self).__name__}'s multiplicative smoothing needs positive values"
            )
        shortest = self.config.window + self.config.output_length + 2
        short = sum(len(item.values) < shortest for item in items)
        if short:
            raise ValueError(
                f"{type(self).__name__} needs series of at least window + output_length + 2 = {shortest} "
                f"train steps; {short} are shorter"
            )
        jobs = [(self.config, items, run) for run in range(self.config.runs)]
        if self.config.workers > 1:
            with ProcessPoolExecutor(max_workers=self.config.workers) as pool:
                results = list(pool.map(run_job, jobs))
        else:
            results = [run_job(job) for job in jobs]
        self.keys = pack_keys(items=items)
        self.forecasts = torch.as_tensor(
            np.mean([forecast for forecast, _ in results], axis=0), dtype=torch.float32
        )
        return float(np.mean([loss for _, loss in results]))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return lookup(
            keys=self.keys,
            forecasts=self.forecasts,
            batch_x=batch_x,
            name=type(self).__name__,
            cache=self.lookup_cache,
        )


def run_job(  # positional: ProcessPoolExecutor.map passes one argument.
    job: tuple[Any, list[Series], int],
) -> tuple[np.ndarray, float]:
    config, items, run = job
    if config.workers > 1:
        torch.set_num_threads(1)
    torch.manual_seed(config.seed * 1000 + run)
    generator = np.random.default_rng(config.seed * 1000 + run)
    if config.ensemble == "simple":
        return _simple_run(config=config, items=items, generator=generator)
    return _specialists_run(config=config, items=items, generator=generator)


def _simple_run(
    *, config: Any, items: list[Series], generator: np.random.Generator
) -> tuple[np.ndarray, float]:
    """ES_RNN.cc: split the series into chunks, one model per chunk, forecasts from the training pass."""
    forecasts = np.zeros((len(items), config.output_length), dtype=np.float64)
    order = generator.permutation(len(items))
    size = len(items) // config.chunks
    losses: list[float] = []
    for chunk in range(config.chunks):
        stop = len(items) if chunk == config.chunks - 1 else (chunk + 1) * size
        members = [int(position) for position in order[chunk * size : stop]]
        model = _Member(config=config, series_count=len(items))
        ring = np.zeros((len(items), config.averaged_epochs, config.output_length))
        for epoch in range(config.training_epochs):
            model.schedule(epoch=epoch, series_rate_too=True)
            for group in _groups(positions=members, size=config.series_batch):
                result = model.step(items=items, positions=group, train=True)
                ring[group, epoch % config.averaged_epochs] = result.forecasts
                losses.extend(result.losses.tolist())
        forecasts[members] = ring[members].mean(axis=1)
    return forecasts, float(np.mean(losses[-len(items) :]))


def _specialists_run(
    *, config: Any, items: list[Series], generator: np.random.Generator
) -> tuple[np.ndarray, float]:
    """ES_RNN_E.cc: `nets` models, each series trained and forecast by its `top` best."""
    count = len(items)
    members = [_Member(config=config, series_count=count) for _ in range(config.nets)]
    assignment: list[list[int]] = [[] for _ in range(config.nets)]
    for _ in range(config.nets // 2):
        for position in range(count):
            assignment[int(generator.integers(config.nets))].append(position)
    ring = np.zeros((count, config.nets, config.averaged_epochs, config.output_length))
    averaged = np.zeros((count, config.nets, config.output_length))
    final = np.zeros((count, config.output_length))
    ranking = np.zeros((count, config.top), dtype=np.int64)
    losses: list[float] = []
    everyone = list(range(count))
    for epoch in range(config.training_epochs):
        for net, model in enumerate(members):
            # The code changes the per-series rate of the first net only.
            model.schedule(epoch=epoch, series_rate_too=net == 0)
            shuffled = [
                int(position) for position in generator.permutation(assignment[net])
            ]
            for group in _groups(positions=shuffled, size=config.series_batch):
                losses.extend(
                    model.step(items=items, positions=group, train=True).losses.tolist()
                )
        performance = np.zeros((count, config.nets))
        for net, model in enumerate(members):
            for group in _groups(positions=everyone, size=config.series_batch):
                result = model.step(items=items, positions=group, train=False)
                performance[group, net] = result.losses
                ring[group, net, epoch % config.averaged_epochs] = result.forecasts
        if epoch >= config.averaged_epochs:
            averaged = ring.mean(axis=2)
            if epoch > 0:
                # The ranking of the previous epoch picks the nets, as in the code's report step.
                final = np.take_along_axis(averaged, ranking[:, :, None], axis=1).mean(
                    axis=1
                )
        ranking = np.argsort(performance, axis=1, kind="stable")[:, : config.top]
        assignment = [[] for _ in range(config.nets)]
        for position in range(count):
            for net in ranking[position]:
                assignment[int(net)].append(position)
        for net in range(config.nets):
            if not assignment[net]:
                draws = generator.integers(count, size=int(count * REFILL_SHARE))
                assignment[net] = [int(position) for position in draws]
    return final, float(np.mean(losses[-count:]))


def _groups(*, positions: list[int], size: int) -> list[list[int]]:
    return [positions[start : start + size] for start in range(0, len(positions), size)]


@dataclass(kw_only=True)
class _Step:
    losses: np.ndarray
    forecasts: np.ndarray


def _device(*, config: Any) -> torch.device:
    """Where a run trains: the CPU, unless a variant's config names a device (`ESRNNBatched`)."""
    chosen = getattr(config, "training_device", "cpu")
    if chosen == "auto":
        chosen = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(chosen)


class _Member:
    """One trained model: the global network, every series' own parameters and their two Adam trainers."""

    def __init__(self, *, config: Any, series_count: int) -> None:
        self.config = config
        self.device = _device(config=config)
        # The code's update follows the sum of its series' losses; a variant may average them.
        self.reduction = getattr(config, "batch_loss", "sum")
        self.network = Network(config=config).to(self.device)
        width = 1 + len(config.season_lengths) + sum(config.season_lengths)
        self.series_parameters = torch.full(
            (series_count, width), SERIES_START, device=self.device
        )
        self.global_adam = _Adam(parameters=list(self.network.parameters()))
        self.series_adam = _Adam(parameters=[self.series_parameters])
        self.rate = config.initial_rate
        self.series_rate = config.initial_rate * config.series_rate_multiplier
        self.schedule_map = dict(config.rate_schedule)

    def schedule(self, *, epoch: int, series_rate_too: bool) -> None:
        if epoch in self.schedule_map:
            self.rate = self.schedule_map[epoch]
            if series_rate_too:
                self.series_rate = (
                    self.schedule_map[epoch] * self.config.series_rate_multiplier
                )

    def step(self, *, items: list[Series], positions: list[int], train: bool) -> _Step:
        """A training pass with one update (`train`), or the specialists' validation pass.

        Each series' loss is its own; the update follows their sum, so one series per step is the code's update."""
        rows = self.series_parameters[positions].clone().requires_grad_(train)
        with torch.set_grad_enabled(train):
            trace = walk(
                config=self.config,
                network=self.network,
                items=[items[position] for position in positions],
                rows=rows,
                train_noise_only=self.config.ensemble == "simple",
            )
        if not train:
            return _Step(
                losses=trace.area_losses.cpu().numpy(), forecasts=trace.forecasts
            )
        self.network.zero_grad(set_to_none=True)
        total = trace.objectives.sum()
        (total / len(positions) if self.reduction == "mean" else total).backward()
        self.global_adam.update(
            gradients=[parameter.grad for parameter in self.network.parameters()],
            rate=self.rate,
            clip=self.config.gradient_clip,
        )
        assert rows.grad is not None
        unique = sorted(set(positions))
        gradient = torch.zeros_like(self.series_parameters)
        gradient.index_add_(0, torch.tensor(positions, device=self.device), rows.grad)
        self.series_adam.update(
            gradients=[gradient],
            rate=self.series_rate,
            clip=self.config.gradient_clip,
            rows=unique,
        )
        return _Step(
            losses=trace.objectives.detach().cpu().numpy(), forecasts=trace.forecasts
        )


@dataclass(kw_only=True)
class _Walk:
    objectives: Tensor
    area_losses: Tensor
    forecasts: np.ndarray


def walk(
    *,
    config: Any,
    network: "Network",
    items: list[Series],
    rows: Tensor,
    train_noise_only: bool,
) -> _Walk:
    """Smooth each series, step the network through its windows, and score and forecast.

    Series are aligned at their first step; steps past a series' end repeat its last value and are masked out."""
    window, steps = config.window, config.output_length
    device = rows.device
    lengths = torch.tensor([len(item.values) for item in items], device=device)
    total = int(lengths.max())
    values = torch.stack(
        [
            torch.cat(
                (
                    torch.as_tensor(item.values),
                    torch.full((total - len(item.values),), float(item.values[-1])),
                )
            )
            for item in items
        ]
    ).to(device)
    levels, seasons = smooth(config=config, values=values, rows=rows)
    # Window k ends at step window - 1 + k; its target starts one step later.
    ends = torch.arange(window - 1, total, device=device)
    windows = values.unfold(1, window, 1)
    for season in seasons:
        windows = windows / season[:, :total].unfold(1, window, 1)
    windows = torch.log(windows / levels[:, ends, None])
    trained = ends[None, :] <= (lengths - steps - 1)[:, None]
    # The simple ensemble adds noise in training steps only; the specialists on every step.
    noisy = trained if train_noise_only else ends[None, :] < lengths[:, None]
    windows = windows + noisy[:, :, None] * torch.randn_like(windows) * config.noise
    if config.categories:
        domain = torch.stack([torch.as_tensor(item.covariates) for item in items]).to(
            device
        )
        windows = torch.cat((windows, domain[:, None].expand(-1, len(ends), -1)), dim=2)
    outputs, first_cells = network(windows=windows)
    last_target = total - steps
    labels = values.unfold(1, steps, 1)[:, window : last_target + 1]
    for season in seasons:
        labels = labels / season.unfold(1, steps, 1)[:, window : last_target + 1]
    labels = torch.log(labels / levels[:, window - 1 : last_target, None])
    count = labels.shape[1]
    pinball = _pinball(
        forecast=outputs[:, :count], actual=labels, quantile=config.quantile
    )
    # Losses start one step after the first window (MIN_INP_SEQ_LEN = 0 in the code).
    scored = trained[:, :count].clone()
    scored[:, 0] = False
    area_losses = (pinball * scored).sum(dim=1) / scored.sum(dim=1)
    objectives = area_losses
    if config.level_penalty > 0 and config.season_lengths:
        objectives = objectives + config.level_penalty * _wiggliness(
            levels=levels, lengths=lengths
        )
    if config.state_penalty > 0:
        cells = torch.stack(first_cells)[:, :, :count].square()
        # ES_RNN_E.cc averages each state's elements; ES_RNN.cc sums them.
        per_state = (
            cells.mean(dim=-1)
            if config.ensemble == "specialists"
            else cells.sum(dim=-1)
        )
        mask = trained[:, :count][None].to(per_state.dtype)
        objectives = objectives + config.state_penalty * (per_state * mask).sum(
            dim=(0, 2)
        ) / mask.sum(dim=(0, 2))
    series = torch.arange(len(items), device=device)
    last = lengths - window
    forecasts = (
        torch.exp(outputs[series, last].detach())
        * levels[series, lengths - 1, None].detach()
    )
    for period, season in zip(config.season_lengths, seasons, strict=True):
        # Indices past the last period repeat it, as the code extends them.
        horizon_index = (
            lengths[:, None] + torch.arange(steps, device=device)[None, :] % period
        )
        forecasts = forecasts * torch.gather(season.detach(), 1, horizon_index)
    return _Walk(
        objectives=objectives,
        area_losses=area_losses.detach(),
        forecasts=forecasts.cpu().numpy().astype(np.float64),
    )


def smooth(*, config: Any, values: Tensor, rows: Tensor) -> tuple[Tensor, list[Tensor]]:
    """Levels `[series, step]` and seasonal indices `[series, step + period]` of Eqs. 1 to 3."""
    alpha = torch.sigmoid(rows[:, 0])
    gammas = torch.sigmoid(rows[:, 1 : 1 + len(config.season_lengths)])
    seasons: list[list[Tensor]] = []
    offset = 1 + len(config.season_lengths)
    for period in config.season_lengths:
        start = torch.exp(rows[:, offset : offset + period])
        # Each index list starts with its initial indices and a copy of the first one.
        seasons.append([*start.unbind(dim=1), start[:, 0]])
        offset += period
    first = values[:, 0]
    for season in seasons:
        first = first / season[0]
    levels = [first]
    for step in range(1, values.shape[1]):
        divisor = torch.ones_like(first)
        for season in seasons:
            divisor = divisor * season[step]
        level = alpha * values[:, step] / divisor + (1 - alpha) * levels[-1]
        levels.append(level)
        current = [season[step] for season in seasons]
        for which, season in enumerate(seasons):
            other = torch.ones_like(first)
            for second, index in enumerate(current):
                if second != which:
                    other = other * index
            gamma = gammas[:, which]
            season.append(
                gamma * values[:, step] / (level * other) + (1 - gamma) * current[which]
            )
    return torch.stack(levels, dim=1), [
        torch.stack(season, dim=1) for season in seasons
    ]


def _pinball(*, forecast: Tensor, actual: Tensor, quantile: float) -> Tensor:
    """Pinball loss of each step, averaged over the horizon and doubled (pinBallLoss)."""
    error = actual - forecast
    weight = torch.where(actual > forecast, quantile, quantile - 1)
    return (error * weight).mean(dim=-1) * 2


def _wiggliness(*, levels: Tensor, lengths: Tensor) -> Tensor:
    """Mean squared change of the log level differences of each series (Sec. 3.1.3)."""
    differences = torch.log(levels[:, 1:] / levels[:, :-1])
    changes = (differences[:, 1:] - differences[:, :-1]).square()
    # A series of length n has n - 2 changes.
    mask = (
        torch.arange(changes.shape[1], device=changes.device)[None, :]
        < (lengths - 2)[:, None]
    )
    return (changes * mask).sum(dim=1) / mask.sum(dim=1)


def _glorot(*, shape: tuple[int, ...]) -> Tensor:
    """DyNet's default ParameterInitGlorot: uniform in +-sqrt(3 * rank / sum of the dimensions)."""
    scale = math.sqrt(3 * len(shape) / sum(shape))
    return (torch.rand(shape) * 2 - 1) * scale


class Network(nn.Module):
    """Blocks of dilated LSTM layers added resNet-style, an optional tanh layer and the linear adapter."""

    def __init__(self, *, config: Any) -> None:
        super().__init__()
        width = config.window + config.categories
        blocks = [
            _Block(
                dilations=dilations,
                input_width=width if index == 0 else config.hidden,
                hidden=config.hidden,
                cell=config.cell,
            )
            for index, dilations in enumerate(config.dilations)
        ]
        self.encoder = nn.ModuleList(blocks)
        self.blocks: list[_Block] = blocks
        self.nonlinear = config.nonlinear
        if config.nonlinear:
            self.mlp_weight = nn.Parameter(
                _glorot(shape=(config.hidden, config.hidden))
            )
            self.mlp_bias = nn.Parameter(_glorot(shape=(config.hidden,)))
        self.adapter_weight = nn.Parameter(
            _glorot(shape=(config.output_length, config.hidden))
        )
        self.adapter_bias = nn.Parameter(_glorot(shape=(config.output_length,)))

    def forward(self, *, windows: Tensor) -> tuple[Tensor, list[Tensor]]:
        """Outputs `[series, step, output_length]` and each block's first-layer cells `[series, step, hidden]`."""
        states = [block.start() for block in self.blocks]
        outputs: list[Tensor] = []
        first_cells: list[list[Tensor]] = [[] for _ in self.blocks]
        for step in range(windows.shape[1]):
            hidden, first_cell = self.blocks[0].add(
                feed=windows[:, step], state=states[0]
            )
            first_cells[0].append(first_cell)
            for index in range(1, len(self.blocks)):
                result, first_cell = self.blocks[index].add(
                    feed=hidden, state=states[index]
                )
                hidden = hidden + result
                first_cells[index].append(first_cell)
            if self.nonlinear:
                hidden = torch.tanh(hidden @ self.mlp_weight.T + self.mlp_bias)
            outputs.append(hidden @ self.adapter_weight.T + self.adapter_bias)
        return torch.stack(outputs, dim=1), [
            torch.stack(cells, dim=1) for cells in first_cells
        ]


class _Block(nn.Module):
    """One stack of dilated LSTM layers (slstm.cpp); each layer reads the state `dilation` steps back."""

    def __init__(
        self,
        *,
        dilations: tuple[int, ...],
        input_width: int,
        hidden: int,
        cell: str,
    ) -> None:
        super().__init__()
        self.dilations = dilations
        self.hidden = hidden
        self.cell = cell
        layers = []
        width = input_width
        for dilation in dilations:
            layer = nn.ParameterDict(
                {
                    "input_weight": nn.Parameter(_glorot(shape=(4 * hidden, width))),
                    "hidden_weight": nn.Parameter(_glorot(shape=(4 * hidden, hidden))),
                    "bias": nn.Parameter(torch.zeros(4 * hidden)),
                }
            )
            if cell == "attentive":
                layer["attention_input"] = nn.Parameter(_glorot(shape=(hidden, width)))
                layer["attention_hidden"] = nn.Parameter(
                    _glorot(shape=(hidden, hidden))
                )
                layer["attention_cell"] = nn.Parameter(_glorot(shape=(hidden, hidden)))
                layer["attention_bias"] = nn.Parameter(torch.zeros(hidden))
                layer["score_weight"] = nn.Parameter(_glorot(shape=(dilation, hidden)))
                layer["score_bias"] = nn.Parameter(torch.zeros(dilation))
            layers.append(layer)
            width = hidden
        self.layers = nn.ModuleList(layers)
        self.typed_layers: list[nn.ParameterDict] = layers

    def start(self) -> list[tuple[list[Tensor], list[Tensor]]]:
        return [([], []) for _ in self.dilations]

    def add(
        self, *, feed: Tensor, state: list[tuple[list[Tensor], list[Tensor]]]
    ) -> tuple[Tensor, Tensor]:
        """One time step `[series, width]` through every layer; returns the top output and the first layer's cell."""
        zero = feed.new_zeros(feed.shape[0], self.hidden)
        signal = feed
        first_cell = zero
        layers = zip(self.dilations, self.typed_layers, strict=True)
        for index, (dilation, layer) in enumerate(layers):
            hiddens, cells = state[index]
            previous = len(hiddens) - 1
            if previous < dilation - 1:
                past_hidden, past_cell = zero, zero
            elif self.cell == "attentive" and dilation > 1:
                scores = torch.tanh(
                    signal @ layer["attention_input"].T
                    + hiddens[previous] @ layer["attention_hidden"].T
                    + cells[previous] @ layer["attention_cell"].T
                    + layer["attention_bias"]
                )
                weights = torch.softmax(
                    scores @ layer["score_weight"].T + layer["score_bias"], dim=1
                )
                past = torch.stack(
                    [hiddens[previous - back] for back in range(dilation)], dim=1
                )
                past_hidden = (weights[:, :, None] * past).sum(dim=1)
                past_cell = cells[previous - dilation + 1]
            else:
                past_hidden = hiddens[previous - dilation + 1]
                past_cell = cells[previous - dilation + 1]
            gates = (
                signal @ layer["input_weight"].T
                + past_hidden @ layer["hidden_weight"].T
                + layer["bias"]
            )
            input_gate, forget_gate, output_gate, candidate = gates.split(
                self.hidden, dim=1
            )
            if self.cell == "residual":
                # ResidualDilatedLSTMBuilder adds forget_bias 1 to the forget gate.
                forget_gate = forget_gate + 1.0
            cell = torch.sigmoid(forget_gate) * past_cell + torch.sigmoid(
                input_gate
            ) * torch.tanh(candidate)
            squashed = torch.tanh(cell)
            if self.cell == "residual" and index > 0:
                # Kim et al.'s shortcut inside the cell: h = o * (input + tanh(c)).
                squashed = signal + squashed
            hidden = torch.sigmoid(output_gate) * squashed
            hiddens.append(hidden)
            cells.append(cell)
            if index == 0:
                first_cell = cell
            signal = hidden
        return signal, first_cell


class _Adam:
    """DyNet's AdamTrainer: one step counter per trainer, global-norm clipping, rows without gradients left alone."""

    def __init__(self, *, parameters: list[Tensor]) -> None:
        self.parameters = parameters
        self.first = [torch.zeros_like(parameter) for parameter in parameters]
        self.second = [torch.zeros_like(parameter) for parameter in parameters]
        self.updates = 0

    def update(
        self,
        *,
        gradients: list[Tensor | None],
        rate: float,
        clip: float,
        rows: list[int] | None = None,
    ) -> None:
        present = [gradient for gradient in gradients if gradient is not None]
        norm = torch.sqrt(
            sum(
                (gradient.square().sum() for gradient in present),
                start=torch.zeros((), device=present[0].device),
            )
        )
        scale = clip / float(norm) if float(norm) > clip else 1.0
        beta_one, beta_two = ADAM_BETAS
        step = self.updates + 1
        corrected = rate * math.sqrt(1 - beta_two**step) / (1 - beta_one**step)
        with torch.no_grad():
            for parameter, gradient, first, second in zip(
                self.parameters, gradients, self.first, self.second, strict=True
            ):
                if gradient is None:
                    continue
                selected = slice(None) if rows is None else rows
                scaled = gradient[selected] * scale
                first[selected] = first[selected] * beta_one + scaled * (1 - beta_one)
                second[selected] = second[selected] * beta_two + scaled.square() * (
                    1 - beta_two
                )
                parameter[selected] -= (
                    corrected
                    * first[selected]
                    / (second[selected].sqrt() + ADAM_EPSILON)
                )
        self.updates += 1
