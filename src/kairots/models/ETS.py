"""ETS, automatic exponential smoothing in the innovations state space framework, picked per series by AICc.

Title: A state space framework for automatic forecasting using exponential smoothing methods
Authors: Hyndman, Koehler, Snyder and Grose
Venue: International Journal of Forecasting, 2002
DOI: 10.1016/S0169-2070(01)00110-8
Preprint: none
Code: none
ID: 2002
Family: Model > Statistical > Exponential smoothing
Tasks: Forecasting

.. rubric:: What

Each candidate model has an additive or multiplicative error, no or an additive (optionally damped) trend, and no, additive or multiplicative seasonality.
Its smoothing parameters and initial states are fitted by maximum likelihood, and the model with the lowest information criterion forecasts the series.
The point forecast is the model's mean path: level plus damped trend, then the seasonal index added or multiplied.

.. rubric:: Source

The models, update equations and likelihood are those of Hyndman et al. (2002) and of Table 2.3 and Section 5.2 of Hyndman, Koehler, Ord and Snyder (2008).
The admissible region follows Hyndman, Akram and Archibald (2008).
The default model space and bounds are the documented defaults of `forecast::ets`, which the M4 organizers ran as their ETS standard.
No code is ported: `forecast` is GPL-3, so this is written from the papers, and its numbers can differ from R's in the last digits or in the chosen model.

.. rubric:: Config fields

`seasonality` is the period, filled from the source; seasonal models are tried only for periods 2 to 24, as `forecast::ets` does.
`errors`, `trends` and `seasons` list the components to try, and `damped` lists the damping choices of trend models.
`restrict` drops the unstable combinations (additive error with multiplicative seasonality), and multiplicative models need positive data.
`criterion` is `aicc`, `aic` or `bic`, and `bounds` is `usual`, `admissible` or `both`, with `lower` and `upper` bounding alpha, beta, gamma and phi.
`max_iterations` caps the Nelder-Mead iterations.

.. rubric:: Notes

Initial states follow Section 2.6 of the 2002 paper.
A centred moving average over up to four years gives the seasonal indices, and a line through the first ten adjusted values gives the level and slope.
The optimizer is Nelder and Mead's simplex (reflection 1, contraction 0.5, expansion 2), stopped at a relative tolerance of 1.5e-8.
A model with too few observations for its parameters (n <= k + 1) is skipped, and a seasonal one needs two full periods for its initial indices.
A constant series, or one with no fitted model, repeats its last value.
It is transductive, as layers/FittedSeries.py explains: one train window per series holds the train history, and the test input finds its forecast.
It runs under `Centralized` with the `Estimator` learner; `group_size` series of similar length are fitted together, and `workers` groups in parallel.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from kairots.layers.FittedSeries import carry_index, collect, lookup, pack_keys
from kairots.limits import Range, check
from kairots.models.base import Model

# Largest period with seasonal models, as in forecast::ets.
MAX_SEASONAL_PERIOD = 24
# Observations behind the initial level and slope (Hyndman et al., 2002, Section 2.6).
INITIAL_POINTS = 10
# Years of data behind the initial seasonal indices.
INITIAL_YEARS = 4
TOLERANCE = 1.5e-8
# Nelder-Mead coefficients and the relative size of the starting simplex.
REFLECTION, CONTRACTION, EXPANSION, SIMPLEX_STEP = 1.0, 0.5, 2.0, 0.1
# Starting smoothing parameters before the bounds are applied.
START = {"alpha": 0.3, "beta": 0.1, "gamma": 0.1, "phi": 0.95}

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]


class ETS(Model):
    GROUP = "Statistical > Exponential smoothing"
    TASKS = ("Forecasting",)
    STRATEGIES = ("Centralized",)
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "ETS"
        head: str = "Forecasting"
        input_length: int = 2794
        output_length: Annotated[int, Range(low=1)] = 18
        input_channels: int = 1
        seasonality: Annotated[int, Range(low=1)] = 1
        errors: tuple[Literal["A", "M"], ...] = ("A", "M")
        trends: tuple[Literal["N", "A"], ...] = ("N", "A")
        seasons: tuple[Literal["N", "A", "M"], ...] = ("N", "A", "M")
        damped: tuple[bool, ...] = (True, False)
        restrict: bool = True
        criterion: Literal["aicc", "aic", "bic"] = "aicc"
        bounds: Literal["usual", "admissible", "both"] = "both"
        lower: tuple[float, float, float, float] = (1e-4, 1e-4, 1e-4, 0.8)
        upper: tuple[float, float, float, float] = (0.9999, 0.9999, 0.9999, 0.98)
        max_iterations: Annotated[int, Range(low=1)] = 2000
        # Series fitted together (in lockstep) and parallel processes over those groups.
        group_size: Annotated[int, Range(low=1)] = 1024
        workers: Annotated[int, Range(low=1)] = 1

        def __post_init__(self) -> None:
            check(self)
            if not (self.errors and self.trends and self.seasons and self.damped):
                raise ValueError(
                    "ETS needs at least one error, trend, season and damping choice"
                )
            if any(
                low > high for low, high in zip(self.lower, self.upper, strict=True)
            ):
                raise ValueError("ETS lower bounds must not exceed upper bounds")
            if self.input_channels != 1:
                raise ValueError("ETS forecasts one series channel")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        # Series keys (layers/FittedSeries.py) and their forecasts.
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
        """Fit every series behind these windows and keep the forecasts of its chosen model."""
        items = collect(batches=batches, keep=self.config.input_length)
        if not items:
            raise ValueError("ETS received no training series")
        # Similar lengths share a group, so the lockstep recursion pads little.
        order = sorted(
            range(len(items)), key=lambda position: len(items[position].values)
        )
        size = self.config.group_size
        groups = [order[start : start + size] for start in range(0, len(order), size)]
        jobs = [
            (
                self.config,
                [items[position].values.astype(np.float64) for position in group],
            )
            for group in groups
        ]
        if self.config.workers > 1:
            with ProcessPoolExecutor(max_workers=self.config.workers) as pool:
                results = list(pool.map(_forecast_job, jobs))
        else:
            results = [_forecast_job(job) for job in jobs]
        output = np.zeros((len(items), self.config.output_length))
        for group, result in zip(groups, results, strict=True):
            output[group] = result
        self.keys = pack_keys(items=items)
        self.forecasts = torch.as_tensor(output, dtype=torch.float32)
        return 0.0

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return lookup(
            keys=self.keys,
            forecasts=self.forecasts,
            batch_x=batch_x,
            name="ETS",
            cache=self.lookup_cache,
        )


def _forecast_job(  # positional: ProcessPoolExecutor.map passes one argument.
    job: tuple[ETS.Config, list[Array]],
) -> Array:
    config, series = job
    return forecast(config=config, series=series)


@dataclass(frozen=True, kw_only=True)
class _Kind:
    error: str
    trend: str
    season: str
    damped: bool

    @property
    def smoothing(self) -> list[str]:
        names = ["alpha"]
        if self.trend != "N":
            names.append("beta")
        if self.season != "N":
            names.append("gamma")
        if self.damped:
            names.append("phi")
        return names


def forecast(*, config: ETS.Config, series: list[Array]) -> Array:
    """Point forecasts `[series, output_length]` of the best model of each series."""
    steps = config.output_length
    result = np.zeros((len(series), steps))
    best = np.full(len(series), np.inf)
    fallback = np.ones(len(series), dtype=bool)
    for index, values in enumerate(series):
        if len(values) == 0:
            raise ValueError("ETS received a series with no finite values")
        result[index] = values[-1]
        if np.ptp(values) == 0:
            fallback[index] = False
            best[index] = -np.inf
    for kind in _kinds(config=config):
        members = [
            index
            for index, values in enumerate(series)
            if best[index] != -np.inf
            and _usable(config=config, kind=kind, values=values)
        ]
        if not members:
            continue
        criteria, forecasts = _fit(
            config=config, kind=kind, series=[series[index] for index in members]
        )
        for slot, index in enumerate(members):
            if criteria[slot] < best[index]:
                best[index] = criteria[slot]
                result[index] = forecasts[slot]
    return result


def _kinds(*, config: ETS.Config) -> list[_Kind]:
    seasonal = 1 < config.seasonality <= MAX_SEASONAL_PERIOD
    kinds = []
    for error in config.errors:
        for trend in config.trends:
            for season in config.seasons if seasonal else ("N",):
                for damped in config.damped:
                    if damped and trend == "N":
                        continue
                    if config.restrict and error == "A" and season == "M":
                        continue
                    kinds.append(
                        _Kind(error=error, trend=trend, season=season, damped=damped)
                    )
    return kinds


def _usable(*, config: ETS.Config, kind: _Kind, values: Array) -> bool:
    """Enough data for the model's parameters and its initialization, and positive data for multiplicative parts."""
    if np.ptp(values) == 0:
        return False
    if "M" in (kind.error, kind.season) and values.min() <= 0:
        return False
    period = config.seasonality if kind.season != "N" else 1
    if kind.season != "N" and len(values) < 2 * period:
        return False
    return _parameter_count(kind=kind, period=period) + 1 < len(values)


def _parameter_count(*, kind: _Kind, period: int) -> int:
    """Smoothing parameters, initial states (one seasonal index is implied) and the error variance."""
    states = 1 + (kind.trend != "N") + (period - 1 if kind.season != "N" else 0)
    return len(kind.smoothing) + states + 1


def _fit(
    *, config: ETS.Config, kind: _Kind, series: list[Array]
) -> tuple[Array, Array]:
    """Fit one model to a group of series; return their criteria and forecasts."""
    period = config.seasonality if kind.season != "N" else 1
    lengths = np.array([len(values) for values in series])
    total = int(lengths.max())
    padded = np.stack(
        [
            np.concatenate((values, np.full(total - len(values), values[-1])))
            for values in series
        ]
    )
    starts = np.stack(
        [
            _start(config=config, kind=kind, values=values, period=period)
            for values in series
        ]
    )

    def objective(*, points: Array) -> Array:
        return _likelihood(
            config=config,
            kind=kind,
            values=padded,
            lengths=lengths,
            points=points,
            period=period,
        )[0]

    fitted = _nelder_mead(
        objective=objective, start=starts, max_iterations=config.max_iterations
    )
    likelihood, states = _likelihood(
        config=config,
        kind=kind,
        values=padded,
        lengths=lengths,
        points=fitted,
        period=period,
    )
    parameters = _parameter_count(kind=kind, period=period)
    if config.criterion == "aic":
        criteria = likelihood + 2 * parameters
    elif config.criterion == "bic":
        criteria = likelihood + np.log(lengths) * parameters
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            criteria = (
                likelihood
                + 2 * parameters
                + 2 * parameters * (parameters + 1) / (lengths - parameters - 1)
            )
    criteria = np.where(np.isfinite(criteria), criteria, np.inf)
    smoothing = _unpack(kind=kind, points=fitted)
    return criteria, _paths(
        kind=kind,
        states=states,
        phi=smoothing["phi"],
        steps=config.output_length,
        period=period,
    )


def _start(*, config: ETS.Config, kind: _Kind, values: Array, period: int) -> Array:
    """Starting point: smoothing parameters inside the bounds, then the heuristic initial states."""
    low, high = config.lower, config.upper
    alpha = min(max(START["alpha"], low[0]), high[0])
    point = [alpha]
    if kind.trend != "N":
        point.append(min(max(START["beta"], low[1]), high[1], alpha))
    if kind.season != "N":
        point.append(min(max(START["gamma"], low[2]), high[2], 1 - alpha))
    if kind.damped:
        point.append(min(max(START["phi"], low[3]), high[3]))
    point.extend(_initial_states(kind=kind, values=values, period=period))
    return np.asarray(point, dtype=np.float64)


def _initial_states(*, kind: _Kind, values: Array, period: int) -> list[float]:
    """Level, slope and the first period - 1 seasonal indices (Hyndman et al., 2002, Section 2.6)."""
    adjusted = values
    indices: list[float] = []
    if kind.season != "N":
        span = values[: min(len(values), INITIAL_YEARS * period)]
        trend = _centred_average(values=span, period=period)
        known = np.isfinite(trend)
        detrended = (
            span[known] - trend[known]
            if kind.season == "A"
            else span[known] / trend[known]
        )
        positions = np.arange(len(span))[known] % period
        figure = np.array(
            [detrended[positions == position].mean() for position in range(period)]
        )
        figure = (
            figure - figure.mean() if kind.season == "A" else figure / figure.mean()
        )
        # Indices s_{-m+1}, ..., s_0 belong to the first period's steps; the last is implied.
        indices = figure[: period - 1].tolist()
        whole = np.resize(figure, len(values))
        adjusted = values - whole if kind.season == "A" else values / whole
    points = adjusted[: min(len(adjusted), INITIAL_POINTS)]
    if kind.trend == "N":
        return [float(points.mean()), *indices]
    times = np.arange(1, len(points) + 1, dtype=np.float64)
    slope, intercept = np.polyfit(times, points, 1)
    return [float(intercept), float(slope), *indices]


def _centred_average(*, values: Array, period: int) -> Array:
    """The 2 x m centred moving average for even m, the m-point one for odd m; NaN where it does not reach."""
    weights = np.ones(period) / period
    if period % 2 == 0:
        weights = np.concatenate(([0.5], np.ones(period - 1), [0.5])) / period
    half = len(weights) // 2
    result = np.full(len(values), np.nan)
    if len(values) >= len(weights):
        result[half : len(values) - half] = np.convolve(values, weights, mode="valid")
    return result


def _unpack(*, kind: _Kind, points: Array) -> dict[str, Array]:
    names = kind.smoothing
    smoothing = {name: points[:, column] for column, name in enumerate(names)}
    ones = np.ones(points.shape[0])
    smoothing.setdefault("beta", ones * 0)
    smoothing.setdefault("gamma", ones * 0)
    smoothing.setdefault("phi", ones)
    smoothing["states"] = points[:, len(names) :]
    return smoothing


def _feasible(
    *, config: ETS.Config, kind: _Kind, smoothing: dict[str, Array], period: int
) -> Mask:
    alpha, beta, gamma, phi = (
        smoothing[name] for name in ("alpha", "beta", "gamma", "phi")
    )
    low, high = config.lower, config.upper
    ok = np.ones(len(alpha), dtype=bool)
    if config.bounds in ("usual", "both"):
        ok &= (alpha >= low[0]) & (alpha <= high[0])
        if kind.trend != "N":
            ok &= (beta >= low[1]) & (beta <= high[1]) & (beta <= alpha)
        if kind.season != "N":
            ok &= (gamma >= low[2]) & (gamma <= high[2]) & (gamma <= 1 - alpha)
        if kind.damped:
            ok &= (phi >= low[3]) & (phi <= high[3])
    if config.bounds in ("admissible", "both"):
        ok &= _admissible(
            kind=kind, alpha=alpha, beta=beta, gamma=gamma, phi=phi, period=period
        )
    return ok


def _admissible(
    *, kind: _Kind, alpha: Array, beta: Array, gamma: Array, phi: Array, period: int
) -> Mask:
    """Stability region of the linear models (Hyndman, Akram and Archibald, 2008)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (phi > 0) & (phi <= 1 + 1e-8)
        ok &= (alpha > 1 - 1 / phi) & (alpha < 1 + 1 / phi)
        if kind.trend != "N":
            ok &= (beta > alpha * (phi - 1)) & (beta < (1 + phi) * (2 - alpha))
        if kind.season == "N":
            return ok
        ok &= (gamma > np.maximum(-phi * alpha, 0)) & (gamma < 1 + 1 / phi - alpha)
    # Roots of phi(1 - a - g) + (a + b - a phi + g - 1) z + (a + b - a phi) (z^2 + ... + z^(m-1)) + (a + b - phi) z^m + z^(m+1).
    count = len(alpha)
    coefficients = np.zeros((count, period + 2))
    coefficients[:, 0] = phi * (1 - alpha - gamma)
    coefficients[:, 1] = alpha + beta - alpha * phi + gamma - 1
    coefficients[:, 2:period] = (alpha + beta - alpha * phi)[:, None]
    coefficients[:, period] = alpha + beta - phi
    coefficients[:, period + 1] = 1
    companion = np.zeros((count, period + 1, period + 1))
    companion[:, 0, :] = -coefficients[:, period::-1][:, : period + 1]
    companion[:, np.arange(1, period + 1), np.arange(period)] = 1
    finite = np.isfinite(companion).all(axis=(1, 2))
    radius = np.full(count, np.inf)
    if finite.any():
        radius[finite] = np.abs(np.linalg.eigvals(companion[finite])).max(axis=1)
    return ok & (radius <= 1 + 1e-10)


def _likelihood(
    *,
    config: ETS.Config,
    kind: _Kind,
    values: Array,
    lengths: NDArray[np.int64],
    points: Array,
    period: int,
) -> tuple[Array, tuple[Array, Array, Array]]:
    """-2 log-likelihood up to a constant (Section 5.2 of the 2008 book), and the final states."""
    smoothing = _unpack(kind=kind, points=points)
    feasible = _feasible(config=config, kind=kind, smoothing=smoothing, period=period)
    alpha, beta, gamma, phi = (
        smoothing[name] for name in ("alpha", "beta", "gamma", "phi")
    )
    states = smoothing["states"]
    count = len(alpha)
    level = states[:, 0].copy()
    slope = states[:, 1].copy() if kind.trend != "N" else np.zeros(count)
    if kind.season != "N":
        given = states[:, 1 + (kind.trend != "N") :]
        implied = (period if kind.season == "M" else 0) - given.sum(axis=1)
        # Column 0 is s_{t-m}, the index of the coming step.
        seasonal = np.concatenate((given, implied[:, None]), axis=1)
    else:
        seasonal = np.ones((count, 1)) if kind.season == "M" else np.zeros((count, 1))
    squares = np.zeros(count)
    logs = np.zeros(count)
    positive = np.ones(count, dtype=bool)
    with np.errstate(all="ignore"):
        for step in range(values.shape[1]):
            active = step < lengths
            index = seasonal[:, 0]
            base = level + phi * slope if kind.trend != "N" else level
            if kind.season == "A":
                mean = base + index
            elif kind.season == "M":
                mean = base * index
            else:
                mean = base
            actual = values[:, step]
            if kind.error == "A":
                error = actual - mean
            else:
                error = (actual - mean) / mean
                positive &= ~active | (mean > 0)
                logs = logs + np.where(active, np.log(np.abs(mean)), 0)
            squares = squares + np.where(active, error**2, 0)
            new_level, new_slope, new_index = _update(
                kind=kind,
                base=base,
                mean=mean,
                index=index,
                error=error,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                damped_slope=phi * slope,
            )
            level = np.where(active, new_level, level)
            slope = np.where(active, new_slope, slope)
            if kind.season != "N":
                rotated = np.concatenate((seasonal[:, 1:], new_index[:, None]), axis=1)
                seasonal = np.where(active[:, None], rotated, seasonal)
        likelihood = lengths * np.log(squares)
        if kind.error == "M":
            likelihood = likelihood + 2 * logs
    likelihood = np.where(
        feasible & positive & np.isfinite(likelihood), likelihood, np.inf
    )
    return likelihood, (level, slope, seasonal)


def _update(
    *,
    kind: _Kind,
    base: Array,
    mean: Array,
    index: Array,
    error: Array,
    alpha: Array,
    beta: Array,
    gamma: Array,
    damped_slope: Array,
) -> tuple[Array, Array, Array]:
    """State updates of Table 2.3 (Hyndman et al., 2008): level, slope and the new seasonal index."""
    if kind.error == "A":
        scale = index if kind.season == "M" else 1.0
        level = base + alpha * error / scale
        slope = damped_slope + beta * error / scale
        new_index = index + gamma * error / (base if kind.season == "M" else 1.0)
        return level, slope, new_index
    if kind.season == "A":
        return (
            base + alpha * mean * error,
            damped_slope + beta * mean * error,
            index + gamma * mean * error,
        )
    level = base * (1 + alpha * error)
    slope = damped_slope + beta * base * error
    return level, slope, index * (1 + gamma * error)


def _paths(
    *,
    kind: _Kind,
    states: tuple[Array, Array, Array],
    phi: Array,
    steps: int,
    period: int,
) -> Array:
    """Mean forecasts: level plus the summed damped slope, with the seasonal index of each step."""
    level, slope, seasonal = states
    powers = phi[:, None] ** np.arange(1, steps + 1)[None, :]
    damping = np.cumsum(powers, axis=1)
    base = (
        level[:, None] + damping * slope[:, None]
        if kind.trend != "N"
        else np.repeat(level[:, None], steps, axis=1)
    )
    if kind.season == "N":
        return base
    index = seasonal[:, np.arange(steps) % period]
    return base + index if kind.season == "A" else base * index


def _nelder_mead(
    *, objective: "_Objective", start: Array, max_iterations: int
) -> Array:
    """Nelder and Mead's simplex search, run for every series of the group in lockstep."""
    count, size = start.shape
    step = np.where(np.abs(start) > 0, np.abs(start) * SIMPLEX_STEP, SIMPLEX_STEP)
    simplex = np.repeat(start[:, None, :], size + 1, axis=1)
    simplex[:, 1:][:, np.arange(size), np.arange(size)] += step
    scores = np.stack(
        [objective(points=simplex[:, vertex]) for vertex in range(size + 1)], axis=1
    )
    rows = np.arange(count)
    for _ in range(max_iterations):
        order = np.argsort(scores, axis=1, kind="stable")
        simplex = np.take_along_axis(simplex, order[:, :, None], axis=1)
        scores = np.take_along_axis(scores, order, axis=1)
        best, worst, second = scores[:, 0], scores[:, -1], scores[:, -2]
        with np.errstate(invalid="ignore"):
            done = worst <= best + TOLERANCE * (np.abs(best) + TOLERANCE)
        done |= ~np.isfinite(best)
        if done.all():
            break
        centre = simplex[:, :-1].mean(axis=1)
        reflected = centre + REFLECTION * (centre - simplex[:, -1])
        reflected_score = objective(points=reflected)
        expanded = centre + EXPANSION * (reflected - centre)
        expanded_score = objective(points=expanded)
        outside = reflected_score < worst
        contracted = np.where(
            outside[:, None],
            centre + CONTRACTION * (reflected - centre),
            centre + CONTRACTION * (simplex[:, -1] - centre),
        )
        contracted_score = objective(points=contracted)
        new_point = simplex[:, -1].copy()
        new_score = worst.copy()
        expand = reflected_score < best
        better = expand & (expanded_score < reflected_score)
        take_reflected = (expand & ~better) | (~expand & (reflected_score < second))
        contract = ~expand & ~(reflected_score < second)
        accept = contract & (contracted_score < np.minimum(reflected_score, worst))
        new_point[better], new_score[better] = expanded[better], expanded_score[better]
        new_point[take_reflected] = reflected[take_reflected]
        new_score[take_reflected] = reflected_score[take_reflected]
        new_point[accept], new_score[accept] = (
            contracted[accept],
            contracted_score[accept],
        )
        shrink = contract & ~accept & ~done
        keep = done
        simplex[rows, -1] = np.where(keep[:, None], simplex[:, -1], new_point)
        scores[:, -1] = np.where(keep, scores[:, -1], new_score)
        if shrink.any():
            simplex[shrink, 1:] = simplex[shrink, :1] + 0.5 * (
                simplex[shrink, 1:] - simplex[shrink, :1]
            )
            for vertex in range(1, size + 1):
                fresh = objective(points=simplex[:, vertex])
                scores[shrink, vertex] = fresh[shrink]
    order = np.argmin(scores, axis=1)
    return simplex[rows, order]


class _Objective(Protocol):
    def __call__(self, *, points: Array) -> Array: ...
