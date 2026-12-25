"""Forecast related series jointly with past and known-future covariates, mixing time with xLSTM and variates with attention.

Title: TiRex-2: Generalizing TiRex to Multivariate Data and Streaming
Authors: Podest et al.
Venue: preprint
DOI: none
Preprint: arXiv:2607.01204v1
Code: https://github.com/NX-AI/tirex-2/tree/b8fc1fde0e70adf8d5d914d7c22f0031250be71a
ID: 29393
Family: Model > Recurrent > xLSTM, Model > Transformer > Variate tokens
Tasks: Forecasting
Pretraining data: M1, M3, M4, NN5, CIF2016, Electricity, ExchangeRate, Traffic, PeMS, BeijingAirQuality, ILI, other public sets (paper, Pre-Training Corpus)

Patches, missing-value masks, next-patch levels and one-pass horizons are those of `models/TiRex.py`.
The other parts follow the paper and take from the official code what the paper leaves open:

- Each variate is standardized and compressed by arcsinh; a variate that holds only 0 and 1 passes unchanged.
  The inverse clamps to 20 before sinh.
- Blocks alternate mLSTM and sLSTM, starting with mLSTM, unless `mlstm_at` names other positions.
- The time mixer reads every variate forwards.
  Covariates known over the horizon also run backwards through the same cell, and a linear map merges both directions.
- The variate mixer attends among the variates of one sample at each token, then applies a SiLU network of width 4 `d_model`.
  Covariates cannot read targets, and a lone variate skips the mixer.
- The levels are sorted.

Without `target_channels` every channel is a target.
`postprocess` is not in the paper: "bands" is the official recalibration of the interval widths, and "trend" also differences targets with a clear linear trend.
`sign_flip` averages the forecast with the mirrored forecast of the negated input.
`official_checkpoint` is a local directory with the official `config.json` and `model.safetensors`; their settings must match this config.

The recurrent product runs in float32, where the official kernels round it to bfloat16.
With the published weights the forecasts then differ by at most 0.4% of a series' deviation, and by less than 0.001% once that rounding is removed.
The paper trains 99 levels, but its parameter counts (38.4 and 44.1 million) fit a head of 9.
The paper clips each gradient value at 1, and the KairoTS learners clip the gradient norm.
The limit on the influence of one sample has no formula or released code and is not included.
Streaming inference and the synthetic coupled series are not included either.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.NextPatchForecaster import NextPatchForecaster
from kairots.layers.xLSTMLargeBlock import GATE_CAP
from kairots.limits import Range


class TiRex2(NextPatchForecaster):
    GROUP = ("Recurrent > xLSTM", "Transformer > Variate tokens")
    TASKS = ("ProbabilisticForecasting",)
    COVARIATES = ("past", "calendar")
    REQUIRES = {"learner.name": ("ContiguousPatchMasking",)}
    FORGET_GATE_CLIP = GATE_CAP
    BIDIRECTIONAL = True

    @dataclass(kw_only=True)
    class Config(NextPatchForecaster.Config):
        """Vaswani et al.: d_model token width and d_ff hidden width of the input and output projections."""

        name: str = "TiRex2"
        output_length: Annotated[int, Range(low=1)] = 320
        output_channels: Annotated[int, Range(low=1)] = 7
        num_quantiles: Annotated[int, Range(low=1)] = 99
        dropout: Annotated[float, Range(low=0.0, high=1.0, high_open=True)] = 0.1
        mlstm_at: tuple[int, ...] = (0, 2, 4, 6, 8, 10)
        postprocess: Literal["none", "bands", "trend"] = "none"
        sign_flip: bool = False
        official_checkpoint: str = ""

        def __post_init__(self) -> None:
            super().__post_init__()
            if self.postprocess != "none" and self.num_quantiles % 2 == 0:
                raise ValueError("TiRex2 postprocess needs a median level")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: TiRex2.Config = config
        self.variate_encoder = nn.ModuleList(
            _VariateMixer(
                d_model=config.d_model, heads=config.heads, dropout=config.dropout
            )
            for _ in range(config.encoder_layers)
        )
        self.encoder_norm.eps = 1e-7
        if config.official_checkpoint:
            self._load_official(directory=Path(config.official_checkpoint))

    def forecast(self, *, batch_x: Tensor) -> Tensor:
        levels = self._single_pass(batch_x=batch_x)
        if self.config.sign_flip:
            mirrored = -self._single_pass(batch_x=-batch_x).flip(-1)
            levels = (levels + mirrored) / 2
        return levels

    def _single_pass(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if config.postprocess == "none":
            levels = super().forecast(batch_x=batch_x)[:, :, : config.output_channels]
            return levels.sort(-1).values
        history = batch_x[:, : config.input_length, : config.output_channels]
        differenced = torch.zeros_like(history[:, :1], dtype=torch.bool)
        if config.postprocess == "trend":
            differenced = has_trend(history=history)
            steps = torch.cat([history[:, :1] * 0, history.diff(dim=1)], dim=1)
            batch_x = batch_x.clone()
            batch_x[:, : config.input_length, : config.output_channels] = torch.where(
                differenced, steps, history
            )
        levels = super().forecast(batch_x=batch_x)[:, :, : config.output_channels]
        levels = torch.where(
            differenced.unsqueeze(-1),
            _integrate(levels=levels, last=_last_value(history=history)),
            _rescale_bands(levels=levels),
        )
        return levels.sort(-1).values

    def next_patches(self, *, series: Tensor) -> Tensor:
        levels = super().next_patches(series=series)
        return levels[:, :, : self.config.output_channels] if self.training else levels

    def encode(self, *, tokens: Tensor, series: Tensor) -> Tensor:
        batch, _, channels = series.shape
        count = self.config.output_channels
        future = series[:, self.config.input_length :].isfinite().any(1)
        future[:, :count] = False
        reverse = future.flatten().nonzero().squeeze(1)
        # allowed[query, key]: a covariate may not read a target.
        is_target = torch.arange(channels, device=tokens.device) < count
        allowed = is_target.unsqueeze(1) | ~is_target.unsqueeze(0)
        for block, mixer in zip(self.encoder, self.variate_encoder, strict=True):
            tokens = block(features=tokens, reverse=reverse)
            if channels > 1:
                variates = tokens.unflatten(0, (batch, channels)).transpose(1, 2)
                mixed = mixer(features=variates.flatten(0, 1), allowed=allowed)
                tokens = mixed.unflatten(0, (batch, -1)).transpose(1, 2).flatten(0, 1)
        return tokens

    def scale(self, *, rows: Tensor) -> Tensor:
        binary = ((rows == 0) | (rows == 1) | rows.isnan()).all(-1, keepdim=True)
        self.binary = binary
        return torch.where(binary, rows, torch.arcsinh(super().scale(rows=rows)))

    def unscale(self, *, rows: Tensor) -> Tensor:
        restored = super().unscale(rows=torch.sinh(rows.float().clamp(-20.0, 20.0)))
        return torch.where(self.binary.unsqueeze(1), rows, restored)

    def _load_official(self, *, directory: Path) -> None:
        try:
            from safetensors.torch import load_file
        except ImportError as error:
            raise RuntimeError(
                "TiRex2 official_checkpoint needs the 'safetensors' package"
            ) from error
        settings = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        expected = official_settings(settings=settings)
        for name, value in expected.items():
            if getattr(self.config, name) != value:
                raise ValueError(
                    f"TiRex2 checkpoint has {name} {value!r}, "
                    f"the config has {getattr(self.config, name)!r}"
                )
        norm = settings.get("stack_out_norm_config") or {}
        self.encoder_norm.eps = norm.get("eps", 1e-7)
        state = load_file(directory / "model.safetensors")
        self.load_state_dict(official_state(state=state, heads=self.config.heads))


class _VariateMixer(nn.Module):
    """Attention among the variates of one sample with RMS-normalized queries and keys, then a SiLU network."""

    def __init__(self, *, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.attention_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.feedforward_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.expand = nn.Linear(d_model, 4 * d_model, bias=False)
        self.contract = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, *, features: Tensor, allowed: Tensor) -> Tensor:
        normalized = self.attention_norm(features)
        queries, keys, values = (
            projection(normalized).unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for projection in (self.query, self.key, self.value)
        )
        width = queries.shape[-1]
        attended = functional.scaled_dot_product_attention(
            functional.rms_norm(queries, (width,)),
            functional.rms_norm(keys, (width,)),
            values,
            attn_mask=allowed,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = self.output(attended.transpose(1, 2).flatten(2))
        features = features + self._drop(attended)
        hidden = functional.silu(self.expand(self.feedforward_norm(features)))
        return features + self.contract(self._drop(hidden))

    def _drop(self, features: Tensor) -> Tensor:  # positional: like nn.Dropout.
        return functional.dropout(features, self.dropout, training=self.training)


def has_trend(*, history: Tensor) -> Tensor:
    """[batch, 1, channels]: a least-squares line explains 87% of the variance and spans 1.5 deviations."""
    values = history.double()
    present = values.isfinite()
    count = present.sum(1, keepdim=True)
    position = torch.arange(history.shape[1], device=history.device).view(1, -1, 1)
    position = position.double().expand_as(values)
    values = torch.where(present, values, 0.0)
    position = torch.where(present, position, 0.0)
    values = torch.where(present, values - values.sum(1, keepdim=True) / count, 0.0)
    position = torch.where(
        present, position - position.sum(1, keepdim=True) / count, 0.0
    )
    covariance = (position * values).sum(1, keepdim=True)
    spread = position.square().sum(1, keepdim=True)
    energy = values.square().sum(1, keepdim=True)
    deviation = (energy / (count - 1)).sqrt()
    score = (covariance / spread / deviation).abs() * history.shape[1]
    explained = covariance.square() / (spread * energy)
    return (count >= 4) & (deviation >= 1e-12) & (score >= 1.5) & (explained >= 0.87)


def _last_value(*, history: Tensor) -> Tensor:
    """[batch, 1, channels]: the last present value of each target, 0 if there is none."""
    index = history.isfinite().long().cumsum(1).argmax(1, keepdim=True)
    return history.gather(1, index).nan_to_num(nan=0.0)


def _horizon_factor(*, levels: Tensor, exponent: float) -> Tensor:
    steps = torch.arange(1, levels.shape[1] + 1, device=levels.device)
    return steps.to(levels.dtype).pow(exponent).view(1, -1, 1, 1)


def _rescale_bands(*, levels: Tensor) -> Tensor:
    median = levels[..., levels.shape[-1] // 2, None]
    factor = _horizon_factor(levels=levels, exponent=0.02)
    return median + 0.90**0.5 * factor * (levels - median)


def _integrate(*, levels: Tensor, last: Tensor) -> Tensor:
    """Levels of the series from levels of its steps: a summed median and root-sum-square bands."""
    median = levels[..., levels.shape[-1] // 2, None]
    offset = levels - median
    band = offset.sum(1, keepdim=True).sign() * offset.square().cumsum(1).sqrt()
    factor = _horizon_factor(levels=levels, exponent=0.01)
    return median.cumsum(1) + 1.68**0.5 * factor * band + last.unsqueeze(-1)


def official_settings(*, settings: dict[str, Any]) -> dict[str, Any]:
    """This config's fields as the official `config.json` states them; unsupported settings raise."""
    stack = settings["stack_config"]
    mixers = [stack["templates"][name] for name in stack["recipe"]]
    width, heads = settings["embedding_dim"], mixers[0]["time_mixer"]["num_heads"]
    quantiles = settings["quantiles"]
    levels = len(quantiles)
    supported = {
        "head counts": all(
            mixer[part]["num_heads"] == heads
            for mixer in mixers
            for part in ("time_mixer", "variate_mixer")
        )
        and all(
            mixer["time_mixer"].get("num_slstm_heads") in (None, heads)
            for mixer in mixers
        ),
        "activation": settings["act_func"].rsplit(".", 1)[-1] == "SiLU",
        "scaler": settings["scaler_cfg"].get("use_arcsinh") is True
        and settings["scaler_cfg"].get("binaryaware") is True,
        "query and key norm": settings.get("use_qk_norm", True) is True,
        "output norm": settings.get("stack_out_norm_config") is not None,
        "quantiles": all(
            abs(value - (index + 1) / (levels + 1)) < 1e-6
            for index, value in enumerate(quantiles)
        ),
        "projection widths": int(width * settings["h_expand"])
        == settings["input_ff_dim"],
        "patch sizes": settings["input_patch_size"] == settings["output_patch_size"],
    }
    unsupported = [name for name, passed in supported.items() if not passed]
    if unsupported:
        raise ValueError(f"TiRex2 checkpoint has unsupported {', '.join(unsupported)}")
    return {
        "input_length": settings["context_len"],
        "patch_length": settings["input_patch_size"],
        "d_model": width,
        "d_ff": settings["input_ff_dim"],
        "encoder_layers": settings["num_blocks"],
        "heads": heads,
        "num_quantiles": levels,
        "mlstm_at": tuple(
            index
            for index, mixer in enumerate(mixers)
            if mixer["time_mixer"]["model_type"] == "bi-mlstm"
        ),
    }


_OFFICIAL_NAMES = (
    (r"^input_patch_embedding\.", "patch_embedding."),
    (r"^output_patch_embedding\.", "head."),
    (r"\bhidden_layer\.", "expand."),
    (r"\boutput_layer\.", "contract."),
    (r"\bresidual_layer\.", "shortcut."),
    (r"^stack_out_norm\.", "encoder_norm."),
    (r"^stack\.(\d+)\.time_mixer\.", r"encoder.\1."),
    (r"^stack\.(\d+)\.variate_mixer\.", r"variate_encoder.\1."),
    (r"\bnorm_lstm\.", "xlstm_norm."),
    (r"\bnorm_ffn\.", "feedforward_norm."),
    (r"\bnorm_attn\.", "attention_norm."),
    (r"\bfwd_cell\.", "xlstm."),
    (r"\bin_proj\.", "projection."),
    (r"\bout_proj\.", "output_projection."),
    (r"\bmultihead_norm\.", "output_norm."),
    (r"\b_recurrent_kernel_$", "recurrent_kernel"),
    (r"\b_bias_$", "bias"),
    (r"\bcombination\.", "merge."),
    (r"\bffn\.proj_up_gate\.", "feedforward.gate."),
    (r"\bffn\.proj_up\.", "feedforward.expand."),
    (r"\bffn\.proj_down\.", "feedforward.contract."),
    (r"\bffn\.wi\.", "expand."),
    (r"\bffn\.wo\.", "contract."),
    (r"\battn\.WQ\.", "query."),
    (r"\battn\.WK\.", "key."),
    (r"\battn\.WV\.", "value."),
    (r"\battn\.WO\.", "output."),
)


# The separate layers of published checkpoints, in the order the official code joins them.
_MLSTM_LAYERS = ("q", "k", "v", "ogate_preact", "igate_preact", "fgate_preact")
# The official cell reads the first as its input gate and the second as its forget gate.
_SLSTM_LAYERS = ("fgate", "igate", "zgate", "ogate")


def _fused(*, state: dict[str, Tensor]) -> dict[str, Tensor]:
    """The state with the separate layers of each cell joined; a joined state is returned unchanged."""
    result = dict(state)
    for key in state:
        prefix, found, _ = key.rpartition("ogate_preact.weight")
        if found:
            weights = [result.pop(f"{prefix}{name}.weight") for name in _MLSTM_LAYERS]
            biases = [
                result.pop(f"{prefix}{name}.bias", None) for name in _MLSTM_LAYERS
            ]
            result[f"{prefix}in_proj.weight"] = torch.cat(weights)
            result[f"{prefix}in_proj.bias"] = torch.cat(
                [
                    weight.new_zeros(len(weight)) if bias is None else bias
                    for weight, bias in zip(weights, biases, strict=True)
                ]
            )
        prefix, found, _ = key.rpartition("zgate.weight")
        if found:
            result[f"{prefix}gate_proj.weight"] = torch.stack(
                [result.pop(f"{prefix}{name}.weight") for name in _SLSTM_LAYERS]
            )
            # An alias of `_recurrent_kernel_`.
            result.pop(f"{prefix}recurrent_kernel", None)
    return result


def official_state(*, state: dict[str, Tensor], heads: int) -> dict[str, Tensor]:
    """An official state dict under this model's names and shapes."""
    result = {}
    for key, value in _fused(state=state).items():
        for pattern, replacement in _OFFICIAL_NAMES:
            key = re.sub(pattern, replacement, key)
        if key.endswith("gate_proj.weight"):
            # The four gates in the order input, forget, cell and output.
            prefix = key.removesuffix("gate_proj.weight")
            gates = ("input_gate", "forget_gate", "cell_gate", "output_gate")
            for gate, weight in zip(gates, value, strict=True):
                result[f"{prefix}{gate}.weight"] = weight.contiguous()
        elif key.endswith("recurrent_kernel"):
            result[key] = value.reshape(heads, value.shape[1], -1)
        elif key.endswith("group_norm.weight"):
            result[key] = value - 1.0  # stored here as the distance from one.
        else:
            result[key] = value
    return result
