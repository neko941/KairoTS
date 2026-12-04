"""Search preprocessing settings for a ridge forecaster.

Title: How Good Can Linear Models Be for Time-Series Forecasting?
Authors: Huang et al.
Venue: preprint
DOI: none
Preprint: arXiv:2606.27282v2
Code: https://github.com/SakanaAI/SearchCast/tree/9a12b22525d787c0e0f919b2bd5b26fec5d64d03
ID: 10010
Family: Model > Linear
Tasks: Forecasting

The paper is a preprint with official code, so the default `reference: "code"` follows the code where the two disagree.
`reference: "paper"` follows the paper.

`fit` rebuilds the training series from its time-ordered windows (`learner.chronological`).
The `output_length` steps are cut into blocks of `horizon_group_size` steps, and the channels into groups of `series_group_size`.
Each (block, group) cell runs its own Optuna TPE search of `trials` trials, seeded with `seed`.
A trial draws the lookback (log scale), normalization scope and method, local ratio (log scale) and augmentation.
The Ridge strength is the best of a fixed grid.
It scores the mean validation MSE over `folds` expanding-window folds of the training series (one fold: the first half trains, the second validates).
The best setting is refit on the first `refit_rows` rows of the training series (all when 0) and forecasts every step of its block.
With `pool_series` one model serves a channel group (windows pooled); otherwise each channel gets its own model with the group's setting.

Paper vs code:

- Local normalization: both take the center of the last `ratio * lookback` steps (mean or median).
  Both append a per-window scale as a feature in place of the intercept.
  The paper also divides the window and target by the scale (standard deviation or interquartile range).
  The code only subtracts the center, and its appended scale is always the standard deviation of the centered steps.
- Ridge grid: the code tries 21 strengths in [1e-6, 1e4], the paper 21 in [1e-6, 1e3].
- Trials and folds: the code defaults to 30 trials and 1 fold, the paper uses 20 and 3; 0 picks the value of `reference`.
- The official scripts search on the training and validation rows and refit on the training rows (`refit_rows`, with `data.scaler.fit_rows`).
  The paper cross-validates on the training set.
- The paper adopts `horizon_group_size` 48, the official scripts 24; set it in the config.

Both modes take the code's fold layout and its frequency noise (Fourier coefficients scaled by 1 + N(0, sigma)).
They also take its global normalization: one center and scale over a group's training rows.
The paper says per variate, and its Table 1 uses local normalization only.
"""

import io
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from kairots.models.base import Model

REFERENCES = ("code", "paper")
# Windows per normal-equation block, as in the official solver.
CHUNK = 50000
SEARCHED = "search"


class SearchCast(Model):
    GROUP = "Linear"
    TASKS = ("Forecasting",)
    STRATEGIES = ("LocalOnly", "Centralized")
    REQUIRES = {"learner.name": ("Estimator",), "learner.chronological": (True,)}

    @dataclass(kw_only=True)
    class Config:
        name: str = "SearchCast"
        head: str = "Forecasting"
        reference: str = "code"
        # The longest searchable context; windows carry this much context.
        input_length: int = 2048
        output_length: int = 96
        input_channels: int = 7
        min_lookback: int = 32
        horizon_group_size: int = 24
        # Channels per search group; 0 puts every channel in one group.
        series_group_size: int = 1
        pool_series: bool = False
        # "global", "local" or "search".
        scaler_scope: str = SEARCHED
        # "mean", "robust" or "search".
        scaler_method: str = SEARCHED
        # Fixed local ratio in (0, 1]; 0 searches it.
        local_ratio: float = 0.0
        # "none", "time", "freq" or "search".
        noise_type: str = SEARCHED
        # Fixed augmentation scale; 0 searches it.
        aug_sigma: float = 0.0
        # 0 picks the value of `reference` (code 30 and 1, paper 20 and 3).
        trials: int = 0
        folds: int = 0
        # Weight on the standard deviation of fold MSEs added to their mean.
        fold_penalty: float = 0.0
        refit_rows: int = 0
        seed: int = 0

        def __post_init__(self) -> None:
            if self.reference not in REFERENCES:
                raise ValueError(f"SearchCast reference must be one of {REFERENCES}")
            if not 1 <= self.min_lookback <= self.input_length:
                raise ValueError(
                    "SearchCast min_lookback must lie in [1, input_length]"
                )
            if (
                min(self.output_length, self.input_channels, self.horizon_group_size)
                < 1
            ):
                raise ValueError(
                    "SearchCast output, channel and group sizes must be positive"
                )
            if self.series_group_size < 0 or self.refit_rows < 0:
                raise ValueError(
                    "SearchCast series_group_size and refit_rows must be nonnegative"
                )
            if self.scaler_scope not in ("global", "local", SEARCHED):
                raise ValueError("SearchCast scaler_scope is global, local or search")
            if self.scaler_method not in ("mean", "robust", SEARCHED):
                raise ValueError("SearchCast scaler_method is mean, robust or search")
            if self.noise_type not in ("none", "time", "freq", SEARCHED):
                raise ValueError("SearchCast noise_type is none, time, freq or search")
            if not 0 <= self.local_ratio <= 1 or self.aug_sigma < 0:
                raise ValueError(
                    "SearchCast local_ratio lies in [0, 1], aug_sigma >= 0"
                )
            if self.trials == 0:
                self.trials = 30 if self.reference == "code" else 20
            if self.folds == 0:
                self.folds = 1 if self.reference == "code" else 3
            if self.trials < 1 or self.folds < 1:
                raise ValueError("SearchCast trials and folds must be positive")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        top = 4.0 if config.reference == "code" else 3.0
        # float32 like the official grid, so the chosen strength is the same number.
        self.alphas = torch.logspace(-6, top, 21).double()
        self.register_buffer("state", torch.empty(0, dtype=torch.uint8))
        self._cells: list[dict[str, Any]] | None = None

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
        key = prefix + "state"
        if key in state_dict:
            self.state = torch.empty_like(state_dict[key], device=self.state.device)
        self._cells = None
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _fitted(self) -> list[dict[str, Any]] | None:
        if self.state.numel() == 0:
            return None
        if self._cells is None:
            buffer = io.BytesIO(self.state.cpu().numpy().tobytes())
            self._cells = torch.load(buffer, weights_only=True)["cells"]
        return self._cells

    def fit(self, *, batch_x: Tensor, batch_y: Tensor) -> float:
        """Search and refit every cell on these time-ordered windows; returns the mean best validation MSE."""
        return self.fit_batches(batches=((batch_x, batch_y),))

    def fit_batches(self, *, batches: Any) -> float:
        """`fit` on time-ordered batches of windows, read one batch at a time.
        Only the series they cover is kept, never the windows."""
        import optuna

        config = self.config
        firsts: list[Tensor] = []
        last: tuple[Tensor, Tensor] | None = None
        for batch_x, batch_y in batches:
            batch_x, batch_y = batch_x.cpu(), batch_y.cpu()
            if batch_x.shape[0] == 0 or batch_x.shape[0] != batch_y.shape[0]:
                raise ValueError("SearchCast requires aligned, nonempty batches")
            if batch_x.shape[1:] != (config.input_length, config.input_channels):
                raise ValueError(
                    "SearchCast input windows do not match its configured shape"
                )
            if batch_y.shape[1:] != (config.output_length, config.input_channels):
                raise ValueError("SearchCast futures do not match its configured shape")
            if last is not None:
                batch_x = torch.cat([last[0][None], batch_x])
                batch_y = torch.cat([last[1][None], batch_y])
            # Stride-1 windows in time order overlap step by step.
            if batch_x.shape[0] > 1 and not (
                torch.equal(batch_x[1:, :-1], batch_x[:-1, 1:])
                and torch.equal(batch_x[1:, -1], batch_y[:-1, 0])
            ):
                raise ValueError(
                    "SearchCast needs one client's stride-1 windows in time order "
                    "(learner.chronological)"
                )
            firsts.append(batch_x[:-1, 0])
            last = (batch_x[-1], batch_y[-1])
        if last is None:
            raise ValueError("SearchCast requires aligned, nonempty batches")
        device = self.state.device
        # [channels, steps] training series.
        series = (
            torch.cat([*firsts, last[0], last[1]])
            .T.to(device=device, dtype=torch.float64)
            .contiguous()
        )
        steps = series.shape[1]
        refit_end = config.refit_rows or steps
        if refit_end > steps:
            raise ValueError("SearchCast refit_rows exceeds the training series")
        generator = torch.Generator(device=device).manual_seed(config.seed)
        alphas = self.alphas.to(device)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        group = config.series_group_size or config.input_channels
        cells, scores = [], []
        for first in range(0, config.input_channels, group):
            channels = list(range(first, min(first + group, config.input_channels)))
            data = series[channels]
            for start in range(0, config.output_length, config.horizon_group_size):
                horizons = list(
                    range(
                        start + 1,
                        min(start + config.horizon_group_size, config.output_length)
                        + 1,
                    )
                )
                search = _Search(
                    config=config,
                    data=data,
                    horizons=horizons,
                    alphas=alphas,
                    generator=generator,
                )
                study = optuna.create_study(
                    direction="minimize",
                    sampler=optuna.samplers.TPESampler(seed=config.seed),
                )
                study.optimize(search, n_trials=config.trials)
                if not any(
                    trial.state == optuna.trial.TrialState.COMPLETE
                    for trial in study.trials
                ):
                    raise ValueError(
                        "SearchCast found no context that fits its folds; "
                        "lower min_lookback or lengthen the training series"
                    )
                setting = search.setting(
                    values=study.best_trial.params,
                    alpha=study.best_trial.user_attrs["alpha"],
                )
                pooled = config.pool_series and len(channels) > 1
                members = [channels] if pooled else [[channel] for channel in channels]
                models = []
                for member in members:
                    local = [channels.index(channel) for channel in member]
                    models.append(
                        {
                            "channels": member,
                            **_refit(
                                data=data[local, :refit_end],
                                setting=setting,
                                horizons=horizons,
                                alpha=alphas.new_tensor([setting["alpha"]]),
                                generator=generator,
                            ),
                        }
                    )
                cells.append(
                    {
                        "steps": [step - 1 for step in horizons],
                        "setting": setting,
                        "models": models,
                    }
                )
                scores.append(study.best_value)
        buffer = io.BytesIO()
        torch.save({"cells": cells}, buffer)
        self.state = torch.frombuffer(
            bytearray(buffer.getvalue()), dtype=torch.uint8
        ).to(device=device)
        self._cells = cells
        return float(sum(scores) / len(scores))

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        output = torch.zeros(
            batch_x.shape[0],
            config.output_length,
            config.input_channels,
            device=batch_x.device,
            dtype=torch.float64,
        )
        for cell in self._fitted() or []:
            setting = cell["setting"]
            context = setting["context"]
            for model in cell["models"]:
                channels = model["channels"]
                windows = batch_x[:, -context:, channels].to(torch.float64)
                windows = windows.transpose(1, 2).reshape(-1, context)
                prediction = _predict(
                    windows=windows,
                    setting=setting,
                    theta=model["theta"].to(batch_x.device)[None],
                    center=model["center"],
                    scale=model["scale"],
                )[0]
                output[:, cell["steps"][0] : cell["steps"][-1] + 1, channels] = (
                    prediction.reshape(batch_x.shape[0], len(channels), -1).transpose(
                        1, 2
                    )
                )
        return output.to(batch_x.dtype)


class _Search:
    """One cell's Optuna objective over the group's [channels, steps] training data."""

    def __init__(
        self,
        *,
        config: SearchCast.Config,
        data: Tensor,
        horizons: list[int],
        alphas: Tensor,
        generator: torch.Generator,
    ) -> None:
        self.config = config
        self.data = data
        self.horizons = horizons
        self.alphas = alphas
        self.generator = generator
        steps = data.shape[1]
        if config.folds == 1:
            self.folds = [(steps // 2, steps)]
        else:
            # Expanding window: fold i trains on (i + 1) blocks and validates on the next.
            size = steps // (config.folds + 1)
            self.folds = [
                (size * (index + 1), size * (index + 2))
                for index in range(config.folds)
            ]

    def __call__(self, trial: Any) -> float:  # positional: Optuna objective.
        import optuna

        config = self.config
        context = trial.suggest_int(
            # Optuna draws parameters in name order, so the official name keeps its stream.
            "lookback",
            config.min_lookback,
            config.input_length,
            log=True,
        )
        scope = config.scaler_scope
        if scope == SEARCHED:
            scope = trial.suggest_categorical("scaler_scope", ["global", "local"])
        method = config.scaler_method
        if method == SEARCHED:
            method = trial.suggest_categorical("scaler_method", ["mean", "robust"])
        ratio = 1.0
        if scope == "local":
            ratio = config.local_ratio or trial.suggest_float(
                "local_ratio", 1e-3, 1.0, log=True
            )
        noise = config.noise_type
        if noise == SEARCHED:
            noise = trial.suggest_categorical("noise_type", ["none", "time", "freq"])
        sigma = 0.0
        if noise != "none":
            sigma = config.aug_sigma or trial.suggest_float(
                "aug_sigma", 1e-3, 0.5, log=True
            )
        setting = {
            "reference": config.reference,
            "context": context,
            "scope": scope,
            "method": method,
            "ratio": ratio,
            "noise": noise,
            "sigma": sigma,
        }
        errors = [
            error
            for train_end, validation_end in self.folds
            if (
                error := self._fold(
                    train_end=train_end, validation_end=validation_end, setting=setting
                )
            )
            is not None
        ]
        if not errors:
            raise optuna.TrialPruned()
        stacked = torch.stack(errors)
        error = stacked.mean(dim=0)
        if config.fold_penalty > 0 and len(errors) > 1:
            error = error + config.fold_penalty * stacked.std(dim=0)
        best, index = torch.min(error, dim=0)
        trial.set_user_attr("alpha", self.alphas[index].item())
        return best.item()

    def setting(self, *, values: dict[str, Any], alpha: float) -> dict[str, Any]:
        """The stored setting of the best trial, with fixed values filled in."""
        config = self.config
        scope = values.get("scaler_scope", config.scaler_scope)
        noise = values.get("noise_type", config.noise_type)
        return {
            "reference": config.reference,
            "context": values["lookback"],
            "scope": scope,
            "method": values.get("scaler_method", config.scaler_method),
            "ratio": (config.local_ratio or values.get("local_ratio", 1.0))
            if scope == "local"
            else 1.0,
            "noise": noise,
            "sigma": 0.0
            if noise == "none"
            else config.aug_sigma or values["aug_sigma"],
            "alpha": alpha,
        }

    def _fold(
        self, *, train_end: int, validation_end: int, setting: dict[str, Any]
    ) -> Tensor | None:
        """Validation MSE per Ridge strength, or None when a window does not fit."""
        context = setting["context"]
        if train_end < context:
            return None
        train = _windows(
            data=self.data[:, :train_end], context=context, horizons=self.horizons
        )
        validation = _windows(
            data=self.data[:, train_end - context : validation_end],
            context=context,
            horizons=self.horizons,
        )
        if train is None or validation is None:
            return None
        # Global statistics come from the whole group's training rows.
        center, scale = _global(data=self.data[:, :train_end], method=setting["method"])
        pooled = self.config.pool_series or self.data.shape[0] == 1
        members = (
            [slice(None)]
            if pooled
            else [slice(index, index + 1) for index in range(self.data.shape[0])]
        )
        errors = []
        for member in members:
            contexts, futures = (
                part[member].reshape(-1, part.shape[-1]) for part in train
            )
            theta = _solve(
                contexts=contexts,
                futures=futures,
                setting=setting,
                center=center,
                scale=scale,
                alphas=self.alphas,
                generator=self.generator,
            )
            contexts, futures = (
                part[member].reshape(-1, part.shape[-1]) for part in validation
            )
            prediction = _predict(
                windows=contexts,
                setting=setting,
                theta=theta,
                center=center,
                scale=scale,
            )
            # On the CPU like the official code, so the scores agree to the last digit.
            errors.append(
                (prediction.cpu() - futures.cpu()).square().mean(dim=(-2, -1))
            )
        return torch.stack(errors).mean(dim=0)


def _windows(
    *, data: Tensor, context: int, horizons: list[int]
) -> tuple[Tensor, Tensor] | None:
    """[channels, windows, context] contexts and [channels, windows, horizons] futures."""
    size = context + max(horizons)
    if data.shape[1] < size:
        return None
    windows = data.unfold(1, size, 1)
    futures = windows[:, :, [context + step - 1 for step in horizons]]
    return windows[:, :, :context], futures


def _quantile(*, values: Tensor, q: float) -> Tensor:
    """Linearly interpolated quantile of the last axis, as `torch.quantile` without its size limit."""
    ordered = values.sort(dim=-1).values
    position = q * (values.shape[-1] - 1)
    low = math.floor(position)
    high = min(low + 1, values.shape[-1] - 1)
    return (
        ordered[..., low] + (position - low) * (ordered[..., high] - ordered[..., low])
    )[..., None]


def _statistics(*, values: Tensor, method: str) -> tuple[Tensor, Tensor]:
    """Center and scale over the last axis: mean and standard deviation, or median and interquartile range."""
    if method == "mean":
        center = values.mean(dim=-1, keepdim=True)
        return center, (values.var(dim=-1, keepdim=True, correction=0) + 1e-5).sqrt()
    spread = _quantile(values=values, q=0.75) - _quantile(values=values, q=0.25)
    return _quantile(values=values, q=0.5), spread.clamp_min(1e-5)


def _global(*, data: Tensor, method: str) -> tuple[float, float]:
    # The official code takes these statistics on its float32 series.
    center, scale = _statistics(values=data.reshape(1, -1).float(), method=method)
    return center.item(), scale.item()


def _features(
    *,
    windows: Tensor,
    setting: dict[str, Any],
    center: float,
    scale: float,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor, Tensor, bool]:
    """Regression features, the per-window center and scale that invert futures, and whether an intercept leads."""
    if setting["scope"] == "local":
        last = max(1, int(setting["context"] * setting["ratio"]))
        recent = windows[:, -last:]
        if setting["reference"] == "code":
            # official code: center by the method, scale is always the deviation of the
            # centered steps, appended as a feature, with no intercept.
            local_center = _statistics(values=recent, method=setting["method"])[0]
            local_scale = (
                (recent - local_center).var(dim=-1, keepdim=True, correction=0) + 1e-5
            ).sqrt()
            shifted = _augment(
                values=windows - local_center, setting=setting, generator=generator
            )
            return (
                torch.cat([shifted, local_scale], dim=1),
                local_center,
                torch.ones_like(local_scale),
                False,
            )
        # paper (Sec. 3, Normalization): standardize by the method's statistics and
        # append the scale in place of the intercept.
        local_center, local_scale = _statistics(values=recent, method=setting["method"])
        normalized = _augment(
            values=(windows - local_center) / local_scale,
            setting=setting,
            generator=generator,
        )
        return (
            torch.cat([normalized, local_scale], dim=1),
            local_center,
            local_scale,
            False,
        )
    else:
        local_center = windows.new_full((windows.shape[0], 1), center)
        local_scale = windows.new_full((windows.shape[0], 1), scale)
        normalized = (windows - center) / scale
    normalized = _augment(values=normalized, setting=setting, generator=generator)
    ones = torch.ones_like(normalized[:, :1])
    return torch.cat([ones, normalized], dim=1), local_center, local_scale, True


def _augment(
    *, values: Tensor, setting: dict[str, Any], generator: torch.Generator | None
) -> Tensor:
    """Training-time noise in time or in Fourier amplitude; prediction passes no generator."""
    if generator is None or setting["noise"] == "none" or setting["sigma"] <= 0:
        return values
    sigma = setting["sigma"]
    if setting["noise"] == "time":
        noise = torch.randn(
            values.shape, generator=generator, device=values.device, dtype=values.dtype
        )
        return torch.add(values, noise, alpha=sigma)
    spectrum = torch.fft.rfft(values, dim=1)
    noise = torch.randn(
        spectrum.shape, generator=generator, device=values.device, dtype=values.dtype
    )
    return torch.fft.irfft(spectrum * (1 + sigma * noise), n=values.shape[1], dim=1)


def _solve(
    *,
    contexts: Tensor,
    futures: Tensor,
    setting: dict[str, Any],
    center: float,
    scale: float,
    alphas: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """Closed-form Ridge weights [strengths, features, horizons]; the intercept is not penalized.

    The normal equations add up over blocks of `CHUNK` windows, each with its own noise draw, as the official solver does."""
    gram = right = None
    intercept = False
    for start in range(0, contexts.shape[0], CHUNK):
        features, local_center, local_scale, intercept = _features(
            windows=contexts[start : start + CHUNK],
            setting=setting,
            center=center,
            scale=scale,
            generator=generator,
        )
        part = (futures[start : start + CHUNK] - local_center) / local_scale
        gram = features.T @ features if gram is None else gram + features.T @ features
        product = features.T @ part
        right = product if right is None else right + product
    assert gram is not None and right is not None
    penalty = alphas[:, None].expand(-1, gram.shape[0]).clone()
    if intercept:
        penalty[:, 0] = 0.0
    system = gram + torch.diag_embed(penalty)
    right = right.expand(len(alphas), -1, -1)
    try:
        return torch.cholesky_solve(right, torch.linalg.cholesky(system))
    except RuntimeError:
        try:
            return torch.linalg.solve(system, right)
        except RuntimeError:
            return torch.einsum("kij,kjh->kih", torch.linalg.pinv(system), right)


def _predict(
    *,
    windows: Tensor,
    setting: dict[str, Any],
    theta: Tensor,
    center: float,
    scale: float,
) -> Tensor:
    """Forecasts [strengths, windows, horizons] for weights [strengths, features, horizons]."""
    parts = []
    for start in range(0, windows.shape[0], CHUNK):
        features, local_center, local_scale, _ = _features(
            windows=windows[start : start + CHUNK],
            setting=setting,
            center=center,
            scale=scale,
            generator=None,
        )
        product = torch.einsum("nf,kfh->knh", features, theta)
        parts.append(product * local_scale + local_center)
    return torch.cat(parts, dim=1)


def _refit(
    *,
    data: Tensor,
    setting: dict[str, Any],
    horizons: list[int],
    alpha: Tensor,
    generator: torch.Generator,
) -> dict[str, Any]:
    """Weights for one model on its [channels, steps] refit rows, pooled over its channels."""
    windows = _windows(data=data, context=setting["context"], horizons=horizons)
    if windows is None:
        raise ValueError("SearchCast refit rows are shorter than context plus step")
    center, scale = _global(data=data, method=setting["method"])
    contexts, futures = (part.reshape(-1, part.shape[-1]) for part in windows)
    theta = _solve(
        contexts=contexts,
        futures=futures,
        setting=setting,
        center=center,
        scale=scale,
        alphas=alpha,
        generator=generator,
    )
    return {"theta": theta[0].cpu(), "center": center, "scale": scale}
