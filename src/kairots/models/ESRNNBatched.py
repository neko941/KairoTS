"""A variant of ES-RNN that trains batches of series on a GPU: hours instead of days, and not the submission's optimization.

Title: A hybrid method of exponential smoothing and recurrent neural networks for time series forecasting
Authors: Smyl
Venue: International Journal of Forecasting, 2020
DOI: 10.1016/j.ijforecast.2019.03.017
Preprint: none
Code: https://github.com/Mcompetitions/M4-methods/tree/6c1067e5a57161249b17289a565178dc7a3fb3ca
ID: 118
Family: Model > Statistical > Exponential smoothing, Model > Recurrent > Standard cell
Tasks: Forecasting

.. rubric:: What

This is a KairoTS variant of `ESRNN`, not the paper's method as run in M4.
The model is the same: per-series exponential smoothing, the dilated LSTM blocks, the pinball loss, the level penalty and the ensembles.
Only training differs, so that a whole M4 frequency fits in hours on one GPU.
For the faithful port, which trains one series per update on the CPU and takes days, use `ESRNN`.

.. rubric:: Training differences from ESRNN

- `series_batch` (256) series share one update; the code updates the network after every series.
  An epoch therefore takes about series / 256 network updates instead of one per series, so the network trains on far fewer, smoother steps.
  Each series' own coefficients still get one update per epoch, as in the code.
- The update follows the mean of the batch's losses (`batch_loss` "mean"); the code's single-series update is the same as a sum.
  With a sum, gradient clipping at `gradient_clip` would scale with the batch.
- Training runs on `training_device` ("auto": a GPU when one is visible); the faithful port runs on the CPU.
  On a GPU the random draws (input noise) differ from the CPU's, so runs repeat on one device only.
- `workers` stays 1: runs go one after another on the device.

Everything else, including the learning-rate schedule, the epochs and the forecast averaging, is `ESRNN`'s.
The training settings were not tuned for the batched update: accuracy against the paper's Table 4 is unchecked.

.. rubric:: Config fields

The fields are `ESRNN`'s (a test keeps them in step); `series_batch` and `workers` change, and `batch_loss` and `training_device` are new.
The training code is ESRNN's (`layers/SmoothedRecurrent.py`), with the two new fields read where it trains.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from kairots.layers.SmoothedRecurrent import SmoothedRecurrent, check_settings
from kairots.limits import Range, check
from kairots.models.base import HiddenWidth


class ESRNNBatched(SmoothedRecurrent):
    GROUP = ("Statistical > Exponential smoothing", "Recurrent > Standard cell")
    TASKS = ("Forecasting",)
    STRATEGIES = ("Centralized",)
    # The one-hot domain channels arrive as past covariates after the series.
    COVARIATES = ("past",)
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config):
        name: str = "ESRNNBatched"
        head: str = "Forecasting"
        input_length: Annotated[int, Range(low=1)] = 174
        output_length: Annotated[int, Range(low=1)] = 8
        input_channels: int = 1
        hidden: Annotated[int, Range(low=1)] = 40
        window: Annotated[int, Range(low=1)] = 4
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
        quantile: Annotated[
            float, Range(low=0, low_open=True, high=1, high_open=True)
        ] = 0.45
        level_penalty: float = 80.0
        state_penalty: float = 0.0
        noise: float = 0.001
        ensemble: Literal["simple", "specialists"] = "simple"
        chunks: int = 2
        nets: int = 5
        top: int = 4
        averaged_epochs: Annotated[int, Range(low=1)] = 5
        # Series per update: 256 here, where the code updates after every series.
        series_batch: Annotated[int, Range(low=1)] = 256
        runs: Annotated[int, Range(low=1)] = 9
        # Runs go one after another on the device.
        workers: Annotated[int, Range(low=1, high=1)] = 1
        seed: int = 0
        # "mean" averages the batch's losses for one update; "sum" is the code's update.
        batch_loss: Literal["mean", "sum"] = "mean"
        # "auto" trains on a GPU when one is visible; the faithful ESRNN trains on the CPU.
        training_device: Literal["auto", "cpu", "cuda"] = "auto"

        def __post_init__(self) -> None:
            check(self)
            check_settings(config=self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
