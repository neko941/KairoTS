"""ES-RNN, the M4 winner: per-series exponential smoothing that deseasonalizes and normalizes, and a global dilated LSTM that forecasts.

Title: A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting
Authors: Smyl
Venue: International Journal of Forecasting, 2020
DOI: 10.1016/j.ijforecast.2019.03.017
Preprint: none
Code: https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca
ID: 118
Family: Model > Statistical, Model > Recurrent
Tasks: Forecasting

.. rubric:: What

Each series has its own smoothing coefficients and initial seasonal indices (Eqs. 1 to 3).
Its levels and seasonal indices divide every input and target window, a log squashes them, and a global network maps the window to the horizon (Eqs. 4 to 6).
The network is one or more blocks of dilated LSTM layers, each block added to the next (resNet-style), then a linear adapter.
Training minimizes a pinball loss below the median plus a penalty on the wiggliness of the level, one series per Adam step.
The forecast averages the forecasts of the last epochs, the nets that suit a series best and independent runs.

.. rubric:: Source

The paper says the code is the ultimate description of the method, so this port follows the submission code at the pinned revision.
That is `118 - slaweks17/ES_RNN.zip`: `ES_RNN.cc` (simple ensemble, Monthly and Quarterly), `ES_RNN_E.cc` (ensemble of specialists, the rest) and `slstm.cpp`.
The code is C++ on DyNet by Slawek Smyl, released under the MIT license (`slaweks17/ES_RNN`); this is a PyTorch translation.
The configs `configs/reproduce/M4/Table4-ESRNN-*` hold the final run's settings of each frequency, as the code's parameter blocks give them.

.. rubric:: Config fields

`window` is the input window, `season_lengths` the seasonal periods (none, one, or two for Hourly) and `max_length` how many last points of a series are kept.
`dilations` lists the blocks and the dilation of each layer; `cell` picks standard, residual (Kim et al., 2017) or attentive (Qin et al., 2017) dilated LSTMs.
`nonlinear` inserts a tanh layer before the adapter, and `categories` is the count of trailing one-hot domain channels (6 for M4 with `categories`).
`initial_rate`, `rate_schedule` (epoch, rate), `series_rate_multiplier`, `training_epochs` and `gradient_clip` set the two Adam trainers.
`quantile` is the training percentile divided by 100 and `level_penalty` the level variability penalty (LVP).
`state_penalty` weighs the squared cell state of each block's first layer, and `noise` is the standard deviation of the input noise.
`ensemble` is `simple` (series split into `chunks`, one model per chunk) or `specialists` (`nets` models, each series kept by its `top` best).
`averaged_epochs` last epochs are averaged, and `runs` independent runs are averaged; `workers` runs them in parallel processes.
`series_batch` series share one update; 1 is the code's one-series update, and more is faster but no longer the code's optimization.

.. rubric:: Notes

The method is transductive: training fits every series once, from the single train window that ends at the train cut (`TestFold.last_train_window`).
Inputs are padded on the left (`TestFold.pad_input`) to `max_length`, so the test window's input is the train series, which is how a forecast finds its series.
It runs under `Centralized` with the `Estimator` learner; one `fit_batches` call trains all runs, and the forecasts are kept in buffers.
Where the code and the paper differ, the code holds; docs/explanation/notes.md lists the differences.
Among them: Weekly is non-seasonal, Hourly adds a cell-state penalty, and the specialists change the per-series rate of the first net only.
The simple ensemble forecasts from the training pass, before each update and without noise.
The specialists forecast from a later pass with noise, as the two programs do.
Random draws use NumPy and PyTorch generators seeded from `seed`, so runs repeat; the C++ seeded its specialists from the clock.
Prediction intervals (`ES_RNN_PI.cc`, `ES_RNN_E_PI.cc`) are a separate task with their own loss and are not included.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from kairots.layers.FittedSeries import Series, collect, lookup, pack_keys
from kairots.models.base import HiddenWidth, Model

# DyNet's Adam: betas and epsilon of the submission's AdamTrainer calls.
ADAM_BETAS = (0.9, 0.999)
ADAM_EPSILON = 1e-6
# Per-series parameters start at 0.5 (ParameterCollection::add_parameters({1}, 0.5)).
SERIES_START = 0.5
# A net left with no series gets this share of all series, drawn at random.
REFILL_SHARE = 0.5


class ESRNN(Model):
    GROUP = ("Statistical", "Recurrent")
    TASKS = ("Forecasting",)
    STRATEGIES = ("Centralized",)
    # The one-hot domain channels arrive as past covariates after the series.
    COVARIATES = ("past",)
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config):
        name: str = "ESRNN"
        head: str = "Forecasting"
        input_length: int = 174
        output_length: int = 8
        input_channels: int = 1
        hidden: int = 40
        window: int = 4
        season_lengths: tuple[int, ...] = (4,)
        max_length: int | None = 174
        dilations: tuple[tuple[int, ...], ...] = ((1, 2), (4, 8))
        cell: Literal["standard", "residual", "attentive"] = "standard"
        nonlinear: bool = False
        categories: int = 0
        initial_rate: float = 1e-3
        rate_schedule: tuple[tuple[int, float], ...] = ((10, 1e-4),)
        series_rate_multiplier: float = 1.0
        training_epochs: int = 15
        gradient_clip: float = 20.0
        quantile: float = 0.45
        level_penalty: float = 80.0
        state_penalty: float = 0.0
        noise: float = 0.001
        ensemble: Literal["simple", "specialists"] = "simple"
        chunks: int = 2
        nets: int = 5
        top: int = 4
        averaged_epochs: int = 5
        # Series per update; 1 is the code's update, more trade fidelity for speed.
        series_batch: int = 1
        runs: int = 9
        workers: int = 1
        seed: int = 0

        def __post_init__(self) -> None:
            if min(self.output_length, self.window, self.hidden, self.input_length) < 1:
                raise ValueError("ESRNN lengths and hidden width must be positive")
            if len(self.season_lengths) > 2 or any(
                period < 2 for period in self.season_lengths
            ):
                raise ValueError("ESRNN takes up to two seasonal periods, each >= 2")
            if self.input_channels != 1 + self.categories:
                raise ValueError(
                    "ESRNN reads the series and then its one-hot category channels: "
                    "input_channels must be 1 + categories"
                )
            if self.max_length is not None and self.max_length != self.input_length:
                raise ValueError(
                    "ESRNN max_length must equal input_length (or be null)"
                )
            if not self.dilations or any(not block for block in self.dilations):
                raise ValueError("ESRNN dilations need at least one non-empty block")
            if any(step < 1 for block in self.dilations for step in block):
                raise ValueError("ESRNN dilations must be >= 1")
            if not 0 < self.quantile < 1:
                raise ValueError("ESRNN quantile must lie in (0, 1)")
            if self.training_epochs <= self.averaged_epochs or self.averaged_epochs < 1:
                raise ValueError(
                    "ESRNN needs more training_epochs than averaged_epochs >= 1"
                )
            if self.ensemble == "simple" and self.chunks < 1:
                raise ValueError("ESRNN chunks must be >= 1")
            if self.ensemble == "specialists" and not 1 <= self.top <= self.nets:
                raise ValueError("ESRNN top must lie in [1, nets]")
            if min(self.runs, self.workers, self.series_batch) < 1:
                raise ValueError("ESRNN runs, workers and series_batch must be >= 1")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        # Series keys (layers/FittedSeries.py) and their averaged forecasts.
        self.register_buffer("keys", torch.empty(0, 20, dtype=torch.uint8))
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

    def fit_batches(self, *, batches: list[tuple[Tensor, Tensor]]) -> float:
        """Train every run on the series behind these windows and keep their averaged forecasts."""
        items = collect(batches=batches, keep=self.config.input_length)
        if not items:
            raise ValueError("ESRNN received no training series")
        if any((item.values <= 0).any() for item in items):
            raise ValueError("ESRNN's multiplicative smoothing needs positive values")
        shortest = self.config.window + self.config.output_length + 2
        short = sum(len(item.values) < shortest for item in items)
        if short:
            raise ValueError(
                f"ESRNN needs series of at least window + output_length + 2 = {shortest} "
                f"train steps; {short} are shorter"
            )
        jobs = [(self.config, items, run) for run in range(self.config.runs)]
        if self.config.workers > 1:
            with ProcessPoolExecutor(max_workers=self.config.workers) as pool:
                results = list(pool.map(_run_job, jobs))
        else:
            results = [_run_job(job) for job in jobs]
        self.keys = pack_keys(items=items)
        self.forecasts = torch.as_tensor(
            np.mean([forecast for forecast, _ in results], axis=0), dtype=torch.float32
        )
        return float(np.mean([loss for _, loss in results]))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return lookup(
            keys=self.keys, forecasts=self.forecasts, batch_x=batch_x, name="ESRNN"
        )


def _run_job(  # positional: ProcessPoolExecutor.map passes one argument.
    job: tuple[ESRNN.Config, list[Series], int],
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
    *, config: ESRNN.Config, items: list[Series], generator: np.random.Generator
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
    *, config: ESRNN.Config, items: list[Series], generator: np.random.Generator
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


class _Member:
    """One trained model: the global network, every series' own parameters and their two Adam trainers."""

    def __init__(self, *, config: ESRNN.Config, series_count: int) -> None:
        self.config = config
        self.network = _Network(config=config)
        width = 1 + len(config.season_lengths) + sum(config.season_lengths)
        self.series_parameters = torch.full((series_count, width), SERIES_START)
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
            walk = _walk(
                config=self.config,
                network=self.network,
                items=[items[position] for position in positions],
                rows=rows,
                train_noise_only=self.config.ensemble == "simple",
            )
        if not train:
            return _Step(losses=walk.area_losses.numpy(), forecasts=walk.forecasts)
        self.network.zero_grad(set_to_none=True)
        walk.objectives.sum().backward()
        self.global_adam.update(
            gradients=[parameter.grad for parameter in self.network.parameters()],
            rate=self.rate,
            clip=self.config.gradient_clip,
        )
        assert rows.grad is not None
        unique = sorted(set(positions))
        gradient = torch.zeros_like(self.series_parameters)
        gradient.index_add_(0, torch.tensor(positions), rows.grad)
        self.series_adam.update(
            gradients=[gradient],
            rate=self.series_rate,
            clip=self.config.gradient_clip,
            rows=unique,
        )
        return _Step(losses=walk.objectives.detach().numpy(), forecasts=walk.forecasts)


@dataclass(kw_only=True)
class _Walk:
    objectives: Tensor
    area_losses: Tensor
    forecasts: np.ndarray


def _walk(
    *,
    config: ESRNN.Config,
    network: "_Network",
    items: list[Series],
    rows: Tensor,
    train_noise_only: bool,
) -> _Walk:
    """Smooth each series, step the network through its windows, and score and forecast.

    Series are aligned at their first step; steps past a series' end repeat its last value and are masked out."""
    window, steps = config.window, config.output_length
    lengths = torch.tensor([len(item.values) for item in items])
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
    )
    levels, seasons = _smooth(config=config, values=values, rows=rows)
    # Window k ends at step window - 1 + k; its target starts one step later.
    ends = torch.arange(window - 1, total)
    windows = values.unfold(1, window, 1)
    for season in seasons:
        windows = windows / season[:, :total].unfold(1, window, 1)
    windows = torch.log(windows / levels[:, ends, None])
    trained = ends[None, :] <= (lengths - steps - 1)[:, None]
    # The simple ensemble adds noise in training steps only; the specialists on every step.
    noisy = trained if train_noise_only else ends[None, :] < lengths[:, None]
    windows = windows + noisy[:, :, None] * torch.randn_like(windows) * config.noise
    if config.categories:
        domain = torch.stack([torch.as_tensor(item.covariates) for item in items])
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
    series = torch.arange(len(items))
    last = lengths - window
    forecasts = (
        torch.exp(outputs[series, last].detach())
        * levels[series, lengths - 1, None].detach()
    )
    for period, season in zip(config.season_lengths, seasons, strict=True):
        # Indices past the last period repeat it, as the code extends them.
        horizon_index = lengths[:, None] + torch.arange(steps)[None, :] % period
        forecasts = forecasts * torch.gather(season.detach(), 1, horizon_index)
    return _Walk(
        objectives=objectives,
        area_losses=area_losses.detach(),
        forecasts=forecasts.numpy().astype(np.float64),
    )


def _smooth(
    *, config: ESRNN.Config, values: Tensor, rows: Tensor
) -> tuple[Tensor, list[Tensor]]:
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
    mask = torch.arange(changes.shape[1])[None, :] < (lengths - 2)[:, None]
    return (changes * mask).sum(dim=1) / mask.sum(dim=1)


def _glorot(*, shape: tuple[int, ...]) -> Tensor:
    """DyNet's default ParameterInitGlorot: uniform in +-sqrt(3 * rank / sum of the dimensions)."""
    scale = math.sqrt(3 * len(shape) / sum(shape))
    return (torch.rand(shape) * 2 - 1) * scale


class _Network(nn.Module):
    """Blocks of dilated LSTM layers added resNet-style, an optional tanh layer and the linear adapter."""

    def __init__(self, *, config: ESRNN.Config) -> None:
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
        zero = torch.zeros(feed.shape[0], self.hidden)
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
                (gradient.square().sum() for gradient in present), start=torch.zeros(())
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
