"""A FFORMA-style forecast combination: series features and boosted trees weigh the forecasts of KairoTS models.

Title: FFORMA: Feature-based forecast model averaging
Authors: Montero-Manso et al.
Venue: International Journal of Forecasting, 2020
DOI: 10.1016/j.ijforecast.2019.02.011
Preprint: none
Code: none
ID: none
Family: Model > Statistical > Combination
Tasks: Forecasting

.. rubric:: What

This is a KairoTS variant in the style of FFORMA, not the paper's method.
FFORMA learns, from features of each series, how to weigh the forecasts of nine methods; this does the same with KairoTS models.
Training holds out the last `output_length` points of every series long enough to keep `min_length` points.
Each member forecasts the held-out points from the rest, and its error is the series' OWA: half its sMAPE over Naive2's plus half its MASE over Naive2's.
Boosted trees map the features of the shortened series to one score per member.
They minimize the expected error: the members' errors averaged with the softmax of their scores.
Every member then forecasts each whole series, and the forecast is their average weighted by the softmax of that series' scores.

.. rubric:: Differences from FFORMA

- The members are registered KairoTS models (`members`, default Naive, Naive2 and ETS), not the nine R `forecast` methods.
  Each is built from the registry and used through its model API, as a run would use it.
  ES-RNN can join as `ESRNN` or `ESRNNBatched`; each member trains twice, on the shortened and on the whole series.
- The features are 20 of the paper's 42, written here from their definitions (`features`); the decomposition is a classical moving-average one, not STL.
  Hurst, nonlinearity, unit-root and the ARCH/GARCH statistics are left out.
- The trees are KairoTS's own histogram boosting (`layers/HistogramTrees.py`, as in the `XGBoost` model), not the xgboost library.
  The gradient of the expected error is the paper's; the Hessian is this port's choice, a positive bound, the absolute gradient times (1 - weight).
- No R and no GPL code is used or ported: the paper's formulas are implemented from the paper.

.. rubric:: Config fields

`seasonality` is the period of the series (1: none); `min_length` is the shortest series kept for training the trees after the holdout.
`members` names the KairoTS models to combine, and `member_settings` maps a member's name to fields of its config.
`num_trees`, `max_depth` and `shrinkage` set the boosting; each round grows one tree per member.

.. rubric:: Notes

Like ETS, the method is transductive: it fits each series from the train window that ends at the train cut (`TestFold.last_train_window`).
Inputs are padded on the left (`TestFold.pad_input`), and a forecast finds its series by the hash of its values (`layers/FittedSeries.py`).
The forecasts and each series' member weights are kept in buffers.
"""

import math
from dataclasses import dataclass, field, fields
from typing import Annotated, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from kairots.layers.FittedSeries import (
    Series,
    carry_index,
    collect,
    lookup,
    pack_keys,
    series_key,
)
from kairots.layers.HistogramTrees import build_tree, cuts_for, predict_tree
from kairots.limits import OneOf, Range, check
from kairots.models.base import Model
from kairots.registry import get

Array = NDArray[np.float64]
MEMBERS = ("Naive", "Naive2", "ETS", "ESRNN", "ESRNNBatched")
# A floor under each Hessian term, so a leaf with tiny gradients takes a bounded step.
HESSIAN_FLOOR = 1e-6


class FFORMAStyle(Model):
    GROUP = "Statistical > Combination"
    TASKS = ("Forecasting",)
    STRATEGIES = ("Centralized",)
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "FFORMAStyle"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 2794
        output_length: Annotated[int, Range(low=1)] = 18
        input_channels: Annotated[int, Range(low=1, high=1)] = 1
        seasonality: Annotated[int, Range(low=1)] = 1
        members: tuple[str, ...] = ("Naive", "Naive2", "ETS")
        member_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
        min_length: Annotated[int, Range(low=3)] = 10
        num_trees: Annotated[int, Range(low=1)] = 100
        max_depth: Annotated[int, Range(low=1)] = 6
        shrinkage: Annotated[float, Range(low=0, low_open=True, high=1)] = 0.05

        def __post_init__(self) -> None:
            check(self)
            members = OneOf(MEMBERS)
            if len(self.members) < 2 or len(set(self.members)) != len(self.members):
                raise ValueError("FFORMAStyle combines two or more distinct members")
            unknown = [name for name in self.members if name not in members]
            if unknown:
                raise ValueError(
                    f"FFORMAStyle members must be {members}, got {unknown}"
                )
            extra = sorted(set(self.member_settings) - set(self.members))
            if extra:
                raise ValueError(
                    f"FFORMAStyle member_settings names no member: {extra}"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.register_buffer("keys", torch.empty(0, 20, dtype=torch.uint8))
        # The key index of `keys`, kept between lookups (layers/FittedSeries.py).
        self.lookup_cache: dict[str, Any] = {}
        self.register_buffer("forecasts", torch.empty(0, config.output_length))
        self.register_buffer("weights", torch.empty(0, len(config.members)))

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
        for name in ("keys", "forecasts", "weights"):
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
        """Learn the member weights on held-out ends, then combine the members' forecasts of every whole series."""
        items = collect(batches=batches, keep=self.config.input_length)
        if not items:
            raise ValueError("FFORMAStyle received no training series")
        steps = self.config.output_length
        trained = [
            item for item in items if len(item.values) - steps >= self.config.min_length
        ]
        if len(trained) < 2:
            raise ValueError(
                "FFORMAStyle needs two or more series with min_length points before "
                "the held-out output_length points"
            )
        shortened = [_shorten(item=item, steps=steps) for item in trained]
        held = np.stack([item.values[-steps:] for item in trained]).astype(np.float64)
        errors = owa_errors(
            forecasts=self._member_forecasts(items=shortened),
            reference=self._naive2(items=shortened),
            actual=held,
            histories=[item.values.astype(np.float64) for item in shortened],
            period=self.config.seasonality,
        )
        trees, loss = boost(
            features=features_of(items=shortened, period=self.config.seasonality),
            errors=errors,
            config=self.config,
        )
        scores = predict_scores(
            features=features_of(items=items, period=self.config.seasonality),
            trees=trees,
        )
        weights = _softmax(scores=scores)
        members = self._member_forecasts(items=items)
        self.keys = pack_keys(items=items)
        self.weights = torch.as_tensor(weights, dtype=torch.float32)
        self.forecasts = torch.as_tensor(
            np.einsum("sm,smh->sh", weights, members), dtype=torch.float32
        )
        return loss

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        return lookup(
            keys=self.keys,
            forecasts=self.forecasts,
            batch_x=batch_x,
            name="FFORMAStyle",
            cache=self.lookup_cache,
        )

    def _member_forecasts(self, *, items: list[Series]) -> Array:
        """Forecasts `[series, member, output_length]`; a non-finite forecast repeats the last value."""
        output = np.stack(
            [self._member(name=name, items=items) for name in self.config.members],
            axis=1,
        )
        last = np.array([float(item.values[-1]) for item in items])
        return np.where(np.isfinite(output), output, last[:, None, None])

    def _naive2(self, *, items: list[Series]) -> Array:
        return self._member(name="Naive2", items=items)

    def _member(self, *, name: str, items: list[Series]) -> Array:
        """One member's forecasts `[series, output_length]`, from the registered KairoTS model.

        The member is built from the registry and used through its model API.
        A model that fits (`fit_batches`) first fits every series; each forecast is then read from its input."""
        steps, length = self.config.output_length, self.config.input_length
        model_type = get(category="models", name=name)
        declared = {item.name for item in fields(model_type.Config)}
        shared = {
            "input_length": length,
            "max_length": length,
            "output_length": steps,
            "input_channels": 1,
            "seasonality": self.config.seasonality,
            "season_lengths": (
                (self.config.seasonality,) if self.config.seasonality > 1 else ()
            ),
            "categories": 0,
        }
        settings = _known(
            kind=model_type.Config,
            settings=dict(self.config.member_settings.get(name, {})),
        )
        model = model_type(
            config=model_type.Config(
                **{key: value for key, value in shared.items() if key in declared},
                **settings,
            )
        )
        batch_x = torch.full((len(items), length, 1), math.nan)
        for row, item in enumerate(items):
            kept = torch.as_tensor(item.values[-length:])
            batch_x[row, length - len(kept) :, 0] = kept
        if hasattr(model, "fit_batches"):
            # The targets are missing, so each window's series is its input alone.
            model.fit_batches(
                batches=[(batch_x, torch.full((len(items), steps, 1), math.nan))]
            )
        with torch.no_grad():
            output = model.forecasting(batch_x=batch_x)
        return output[:, :, 0].double().numpy()


def _known(*, kind: Any, settings: dict[str, Any]) -> dict[str, Any]:
    """`member_settings` of one member, checked against its config's fields."""
    names = {item.name for item in fields(kind)}
    unknown = sorted(set(settings) - names)
    if unknown:
        raise ValueError(f"FFORMAStyle member_settings: unknown fields {unknown}")
    return {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in settings.items()
    }


def _shorten(*, item: Series, steps: int) -> Series:
    values = item.values[:-steps]
    return Series(
        key=series_key(values=values), values=values, covariates=item.covariates
    )


def owa_errors(
    *,
    forecasts: Array,
    reference: Array,
    actual: Array,
    histories: list[Array],
    period: int,
) -> Array:
    """Each member's OWA on the held-out points `[series, member]`: sMAPE and MASE, each over Naive2's.

    A Naive2 error of 0 leaves that half unscaled, so a perfect reference does not divide by zero."""

    def smape(prediction: Array) -> Array:  # positional: one array map.
        denominator = np.abs(actual) + np.abs(prediction)
        terms = np.where(
            denominator > 0, 2 * np.abs(actual - prediction) / denominator, 0.0
        )
        return terms.mean(axis=-1)

    scales = np.array(
        [_mase_scale(history=history, period=period) for history in histories]
    )

    def mase(prediction: Array) -> Array:  # positional: one array map.
        return np.abs(actual - prediction).mean(axis=-1) / scales

    reference_smape, reference_mase = smape(reference), mase(reference)
    errors = np.empty(forecasts.shape[:2])
    for member in range(forecasts.shape[1]):
        prediction = forecasts[:, member]
        first = smape(prediction) / np.where(reference_smape > 0, reference_smape, 1)
        second = mase(prediction) / np.where(reference_mase > 0, reference_mase, 1)
        errors[:, member] = 0.5 * (first + second)
    return np.nan_to_num(errors, nan=0.0, posinf=1e6)


def _mase_scale(*, history: Array, period: int) -> float:
    """Mean absolute seasonal difference of the history (lag 1 when it is shorter than two periods)."""
    lag = period if len(history) > period else 1
    differences = np.abs(history[lag:] - history[:-lag])
    scale = float(differences.mean()) if len(differences) else 0.0
    return scale if scale > 0 else 1.0


def _softmax(*, scores: Array) -> Array:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def boost(
    *, features: Array, errors: Array, config: FFORMAStyle.Config
) -> tuple[list[list[list[dict[str, Any]]]], float]:
    """Trees per member that minimize the softmax-weighted error, and the final mean weighted error.

    With weights w = softmax(scores), a series' loss is sum_k w_k e_k.
    Its gradient on score k is w_k (e_k - sum_j w_j e_j).
    The Hessian is the absolute gradient times (1 - w_k), plus a small floor."""
    scores = np.zeros_like(errors)
    trees: list[list[list[dict[str, Any]]]] = [[] for _ in range(errors.shape[1])]
    cuts = cuts_for(features=features, bins=256)
    for _ in range(config.num_trees):
        weights = _softmax(scores=scores)
        expected = (weights * errors).sum(axis=1, keepdims=True)
        gradients = weights * (errors - expected)
        hessians = np.abs(gradients) * (1 - weights) + HESSIAN_FLOOR
        for member in range(errors.shape[1]):
            tree = build_tree(
                features=features,
                gradient=gradients[:, member],
                hessian=hessians[:, member],
                cuts=cuts,
                max_depth=config.max_depth,
                learning_rate=config.shrinkage,
            )
            trees[member].append(tree)
            scores[:, member] += predict_tree(features=features, nodes=tree)
    loss = float((_softmax(scores=scores) * errors).sum(axis=1).mean())
    return trees, loss


def predict_scores(
    *, features: Array, trees: list[list[list[dict[str, Any]]]]
) -> Array:
    scores = np.zeros((len(features), len(trees)))
    for member, member_trees in enumerate(trees):
        for nodes in member_trees:
            scores[:, member] += predict_tree(features=features, nodes=nodes)
    return scores


FEATURES = (
    "log_length",
    "x_acf1",
    "x_acf10",
    "diff1_acf1",
    "diff1_acf10",
    "diff2_acf1",
    "diff2_acf10",
    "seas_acf1",
    "trend",
    "seasonal_strength",
    "spike",
    "linearity",
    "curvature",
    "remainder_acf1",
    "remainder_acf10",
    "entropy",
    "lumpiness",
    "stability",
    "crossing_points",
    "flat_spots",
)


def features_of(*, items: list[Series], period: int) -> Array:
    """`[series, len(FEATURES)]`; a feature a short series cannot have is NaN, which the trees route."""
    return np.stack(
        [
            features(values=item.values.astype(np.float64), period=period)
            for item in items
        ]
    )


def _acf(*, values: Array, lags: int) -> Array:
    """Autocorrelations at lags 1..`lags` (NaN where the series is too short or constant)."""
    centred = values - values.mean()
    denominator = float(np.dot(centred, centred))
    result = np.full(lags, np.nan)
    if denominator == 0:
        return result
    for lag in range(1, min(lags, len(values) - 1) + 1):
        result[lag - 1] = float(np.dot(centred[lag:], centred[:-lag])) / denominator
    return result


def _pair(*, values: Array) -> tuple[float, float]:
    """The first autocorrelation and the sum of squares of the first ten."""
    correlations = _acf(values=values, lags=10)
    if np.isnan(correlations[0]):
        return math.nan, math.nan
    return float(correlations[0]), float(np.nansum(correlations**2))


def features(*, values: Array, period: int) -> Array:
    """The FEATURES of one series, written from the definitions in Hyndman et al.'s feature set (not its code)."""
    count = len(values)
    spread = values.std()
    scaled = (values - values.mean()) / spread if spread > 0 else values * 0.0
    x_acf1, x_acf10 = _pair(values=scaled)
    diff1_acf1, diff1_acf10 = _pair(values=np.diff(scaled))
    diff2_acf1, diff2_acf10 = _pair(values=np.diff(scaled, n=2))
    seas_acf1 = (
        float(_acf(values=scaled, lags=period)[-1])
        if 1 < period < count - 1
        else math.nan
    )
    trend, season, remainder = _decompose(values=scaled, period=period)
    finite = np.isfinite(remainder)
    variance = float(np.var(remainder[finite])) if finite.sum() > 1 else math.nan
    trend_strength = _strength(remainder=remainder, part=trend, variance=variance)
    seasonal_strength = (
        _strength(remainder=remainder, part=season, variance=variance)
        if period > 1
        else math.nan
    )
    kept = remainder[finite]
    if len(kept) > 2:
        # Variance of the leave-one-out variances of the remainder.
        total, squares, size = kept.sum(), np.square(kept).sum(), len(kept)
        means = (total - kept) / (size - 1)
        leave_one_out = (squares - np.square(kept)) / (size - 1) - np.square(means)
        spike = float(np.var(leave_one_out))
    else:
        spike = math.nan
    linearity, curvature = _shape(trend=trend)
    remainder_acf1, remainder_acf10 = (
        _pair(values=kept) if len(kept) > 2 else (math.nan, math.nan)
    )
    width = period if period > 1 else 10
    tiles = [scaled[start : start + width] for start in range(0, count, width)]
    tiles = [tile for tile in tiles if len(tile) == width]
    lumpiness = (
        float(np.var([tile.var() for tile in tiles])) if len(tiles) > 1 else math.nan
    )
    stability = (
        float(np.var([tile.mean() for tile in tiles])) if len(tiles) > 1 else math.nan
    )
    median = np.median(scaled)
    above = scaled > median
    crossing_points = float(np.sum(above[1:] != above[:-1])) / max(count - 1, 1)
    return np.array(
        [
            math.log(count),
            x_acf1,
            x_acf10,
            diff1_acf1,
            diff1_acf10,
            diff2_acf1,
            diff2_acf10,
            seas_acf1,
            trend_strength,
            seasonal_strength,
            spike,
            linearity,
            curvature,
            remainder_acf1,
            remainder_acf10,
            _entropy(values=scaled),
            lumpiness,
            stability,
            crossing_points,
            _flat_spots(values=scaled),
        ]
    )


def _decompose(*, values: Array, period: int) -> tuple[Array, Array, Array]:
    """Classical additive decomposition: centred moving-average trend, per-position seasonal means, remainder."""
    width = period if period > 1 else 3
    count = len(values)
    if count < 2 * width + 1:
        nothing = np.full(count, np.nan)
        return nothing, nothing.copy(), nothing.copy()
    weights = (
        np.full(width, 1 / width)
        if width % 2
        else np.concatenate(([0.5], np.ones(width - 1), [0.5])) / width
    )
    half = len(weights) // 2
    trend = np.full(count, np.nan)
    trend[half : count - half] = np.convolve(values, weights, mode="valid")
    detrended = values - trend
    season = np.zeros(count)
    if period > 1:
        figure = np.array(
            [np.nanmean(detrended[position::period]) for position in range(period)]
        )
        season = (figure - figure.mean())[np.arange(count) % period]
    return trend, season, detrended - season


def _strength(*, remainder: Array, part: Array, variance: float) -> float:
    """max(0, 1 - var(remainder) / var(part + remainder))."""
    joined = part + remainder
    finite = np.isfinite(joined)
    if finite.sum() < 2 or math.isnan(variance):
        return math.nan
    total = float(np.var(joined[finite]))
    return max(0.0, 1 - variance / total) if total > 0 else 0.0


def _shape(*, trend: Array) -> tuple[float, float]:
    """Linear and quadratic coefficients of orthogonal (Legendre) polynomials fitted to the trend."""
    finite = np.isfinite(trend)
    if finite.sum() < 3:
        return math.nan, math.nan
    time = np.linspace(-1, 1, len(trend))[finite]
    coefficients = np.polynomial.legendre.legfit(time, trend[finite], deg=2)
    return float(coefficients[1]), float(coefficients[2])


def _entropy(*, values: Array) -> float:
    """Spectral entropy: Shannon entropy of the normalized periodogram, over its maximum."""
    power = np.abs(np.fft.rfft(values - values.mean()))[1:] ** 2
    if len(power) < 2 or power.sum() == 0:
        return math.nan
    share = power / power.sum()
    share = share[share > 0]
    return float(-(share * np.log(share)).sum() / math.log(len(power)))


def _flat_spots(*, values: Array) -> float:
    """Longest run in one of ten equal-width value bins, over the length."""
    if np.ptp(values) == 0:
        return 1.0
    bins = np.minimum((10 * (values - values.min()) / np.ptp(values)).astype(int), 9)
    longest = run = 1
    for previous, current in zip(bins[:-1], bins[1:], strict=True):
        run = run + 1 if current == previous else 1
        longest = max(longest, run)
    return longest / len(values)
