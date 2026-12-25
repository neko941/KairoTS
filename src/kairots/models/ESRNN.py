"""ES-RNN, the M4 winner: per-series exponential smoothing that deseasonalizes and normalizes, and a global dilated LSTM that forecasts.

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
Where the code and the paper differ, the code holds.
Weekly is non-seasonal, Hourly adds a cell-state penalty, and the specialists change the per-series rate of the first net only.
Daily and Weekly keep 114 and 337 input steps, where the paper says 112 and 335, and the loss skips the first window of each series.
The simple ensemble forecasts from the training pass, before each update and without noise.
The specialists forecast from a later pass with noise, as the two programs do.
Random draws use NumPy and PyTorch generators seeded from `seed`, so runs repeat; the C++ seeded its specialists from the clock.
Prediction intervals (`ES_RNN_PI.cc`, `ES_RNN_E_PI.cc`) are a separate task with their own loss and are not included.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from kairots.layers.SmoothedRecurrent import SmoothedRecurrent, check_settings
from kairots.limits import Range, check
from kairots.models.base import HiddenWidth


class ESRNN(SmoothedRecurrent):
    GROUP = ("Statistical > Exponential smoothing", "Recurrent > Standard cell")
    TASKS = ("Forecasting",)
    STRATEGIES = ("Centralized",)
    # The one-hot domain channels arrive as past covariates after the series.
    COVARIATES = ("past",)
    REQUIRES = {"learner.name": ("Estimator",)}

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config):
        name: str = "ESRNN"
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
        # Series per update; 1 is the code's update, more trade fidelity for speed.
        series_batch: Annotated[int, Range(low=1)] = 1
        runs: Annotated[int, Range(low=1)] = 9
        workers: Annotated[int, Range(low=1)] = 1
        seed: int = 0

        def __post_init__(self) -> None:
            check(self)
            check_settings(config=self)

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
