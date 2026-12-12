"""Predict seizures across patients with a CNN, a learnable-graph GCN, a bidirectional Mamba encoder and a BiLSTM.

Title: CG-MambaNet: A spatiotemporal framework for cross-patient epileptic seizure prediction using CNN-GCN-Mamba-BiLSTM with event-level clinical evaluation
Authors: Chen et al.
Venue: preprint
DOI: none
Preprint: arXiv:2606.08226v1
Code: https://github.com/wjq-learning/EEGMamba/tree/dbc83fa072744201e8897aeb9f65007b952ad323
Code: https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa
ID: 2149457
Family: Model > Convolutional, Model > Graph, Model > StateSpace, Model > Recurrent
Tasks: Classification

A 10 s window `[B, S * P, C]` (16 channels, 200 Hz) is cut into `patches` patches of P samples per channel.
The CNN front-end (Eqs 1-2) runs on each patch alone: depthwise convolutions of width 5 and 15, each with BN and ReLU.
A 1 x 1 convolution 2C -> C, BN and ReLU follow, plus a residual.
Its convolutions carry no bias, which gives the paper's 928 parameters.
A shared Linear P -> d embeds each patch (Eq 3).
Two GCN layers `ReLU(A_hat H W)` mix the channels of every patch (Eqs 4-6).
`A_hat` symmetrically normalizes `A + I`, where `A` is learnable and starts as all ones (user decision; the paper says only "uniform").
The output is `LN(H2 + H0)`.
The `B x C x S x d` tensor becomes `C * S` channel-major tokens.
The encoder is the cited EEGMamba code's: 12 pre-norm Mamba2 blocks with RMSNorm and an fp32 residual.
Each has d_state 64, head dimension 50, expand 2 and convolution width 4.
It flips the sequence after every block and ends with a final RMSNorm.
EEGMamba's Kaiming-normal (fan-out) initialization covers the encoder's Linear and Conv1d weights.
Mamba2 runs here in plain PyTorch: its selective scan is evaluated exactly in quadratic (attention-like) form, so neither Triton nor CUDA kernels are needed.
A two-layer BiLSTM (hidden 128, dropout 0.3 between layers) concatenates its last forward and backward states (Eq 7).
An MLP 256 -> 64 -> 1 with ReLU and dropout gives the seizure logit (Eq 8), returned as class scores `[0, logit]` for the weighted BCE.
`components` "baseline" drops the CNN and the GCN, "cnn" drops the GCN, and "full" keeps both (the paper's Table 6 ablation).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.models.base import Dropout, Model


class CGMambaNet(Model):
    GROUP = ("Convolutional", "Graph", "StateSpace", "Recurrent")
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config):
        name: str = "CGMambaNet"
        head: str = "Classification"
        input_length: int = 2000
        input_channels: int = 16
        num_classes: int = 2
        patches: int = 10
        embedding: int = 200
        mamba_layers: int = 12
        state_size: int = 64
        head_dimension: int = 50
        lstm_hidden: int = 128
        dropout: float = 0.3
        # "full", "cnn" (no GCN) or "baseline" (no CNN, no GCN).
        components: str = "full"

        def __post_init__(self) -> None:
            if self.num_classes != 2:
                raise ValueError("CGMambaNet predicts one seizure logit: num_classes 2")
            if self.components not in ("full", "cnn", "baseline"):
                raise ValueError("CGMambaNet components is full, cnn or baseline")
            if self.input_length % self.patches:
                raise ValueError(
                    "CGMambaNet input_length must split into whole patches"
                )
            if 2 * self.embedding % self.head_dimension:
                raise ValueError(
                    "CGMambaNet 2 * embedding must split into Mamba2 heads"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        channels = config.input_channels
        patch = config.input_length // config.patches
        self.front_end = (
            None if config.components == "baseline" else _FrontEnd(channels=channels)
        )
        self.embed = nn.Linear(patch, config.embedding)
        self.gcn = (
            _GCN(channels=channels, width=config.embedding)
            if config.components == "full"
            else None
        )
        self.encoder = _Encoder(
            width=config.embedding,
            layers=config.mamba_layers,
            state_size=config.state_size,
            head_dimension=config.head_dimension,
        )
        self.lstm = nn.LSTM(
            config.embedding,
            config.lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * config.lstm_hidden, 64),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, 1),
        )

    def classification(self, *, batch_x: Tensor) -> Tensor:
        batch, length, channels = batch_x.shape
        patches = self.config.patches
        # [B, S * P, C] -> [B, C, S, P].
        windows = batch_x.transpose(1, 2).reshape(
            batch, channels, patches, length // patches
        )
        if self.front_end is not None:
            windows = self.front_end(windows=windows)
        features = self.embed(windows)
        if self.gcn is not None:
            features = self.gcn(features=features)
        tokens = self.encoder(hidden=features.flatten(1, 2))
        _, (hidden, _) = self.lstm(tokens)
        summary = torch.cat((hidden[-2], hidden[-1]), dim=1)
        logit = self.classifier(summary)
        return torch.cat((torch.zeros_like(logit), logit), dim=1)


class _FrontEnd(nn.Module):
    """Eqs 1-2 on every patch: [B, C, S, P] -> same shape."""

    def __init__(self, *, channels: int) -> None:
        super().__init__()
        self.short = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2, groups=channels, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.long = nn.Sequential(
            nn.Conv1d(channels, channels, 15, padding=7, groups=channels, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(2 * channels, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )

    def forward(self, *, windows: Tensor) -> Tensor:
        batch, channels, patches, length = windows.shape
        flat = windows.transpose(1, 2).reshape(batch * patches, channels, length)
        out = self.fuse(torch.cat((self.short(flat), self.long(flat)), dim=1)) + flat
        return out.view(batch, patches, channels, length).transpose(1, 2)


class _GCN(nn.Module):
    """Eqs 4-6 over the channel nodes of every patch: [B, C, S, d] -> same shape."""

    def __init__(self, *, channels: int, width: int) -> None:
        super().__init__()
        self.adjacency = nn.Parameter(torch.ones(channels, channels))
        self.weights = nn.ModuleList(
            nn.Linear(width, width, bias=False) for _ in range(2)
        )
        self.norm = nn.LayerNorm(width)

    def normalized(self) -> Tensor:
        adjacency = self.adjacency + torch.eye(
            len(self.adjacency), device=self.adjacency.device
        )
        degree = adjacency.sum(dim=1).rsqrt()
        return degree[:, None] * adjacency * degree[None, :]

    def forward(self, *, features: Tensor) -> Tensor:
        adjacency = self.normalized()
        hidden = features
        for weight in self.weights:
            hidden = functional.relu(
                torch.einsum("ij,bjsd->bisd", adjacency, weight(hidden))
            )
        return self.norm(hidden + features)


class _RMSNorm(nn.Module):
    def __init__(self, *, width: int, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, *, values: Tensor) -> Tensor:
        scale = torch.rsqrt(
            values.float().square().mean(dim=-1, keepdim=True) + self.epsilon
        )
        return (values.float() * scale * self.weight.float()).to(values.dtype)


class _Mamba2(nn.Module):
    """mamba_ssm Mamba2 (ngroups 1, no D head dimension, gated RMSNorm after the gate), in plain PyTorch."""

    def __init__(self, *, width: int, state_size: int, head_dimension: int) -> None:
        super().__init__()
        self.inner = 2 * width
        self.state_size = state_size
        self.head_dimension = head_dimension
        self.heads = self.inner // head_dimension
        convolved = self.inner + 2 * state_size
        self.in_proj = nn.Linear(width, self.inner + convolved + self.heads, bias=False)
        self.conv1d = nn.Conv1d(convolved, convolved, 4, groups=convolved, padding=3)
        # dt log-uniform in [0.001, 0.1], floored at 1e-4, stored as its softplus inverse.
        dt = torch.exp(
            torch.rand(self.heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.heads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = _RMSNorm(width=self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)

    def forward(self, *, u: Tensor) -> Tensor:
        batch, length, _ = u.shape
        gate, convolved, dt = torch.split(
            self.in_proj(u),
            [self.inner, self.inner + 2 * self.state_size, self.heads],
            dim=-1,
        )
        convolved = functional.silu(
            self.conv1d(convolved.transpose(1, 2))[..., :length].transpose(1, 2)
        )
        values, b, c = torch.split(
            convolved, [self.inner, self.state_size, self.state_size], dim=-1
        )
        dt = functional.softplus(dt.float() + self.dt_bias.float())
        decay = dt * -torch.exp(self.A_log.float())
        heads = values.float().view(batch, length, self.heads, self.head_dimension)
        scanned = _scan(values=heads, dt=dt, decay=decay, b=b.float(), c=c.float())
        scanned = (scanned + heads * self.D.float()[:, None]).reshape(
            batch, length, self.inner
        )
        gated = scanned * functional.silu(gate.float())
        return self.out_proj(self.norm(values=gated.to(u.dtype)))


def _scan(*, values: Tensor, dt: Tensor, decay: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """h_t = exp(decay_t) h_{t-1} + dt_t B_t v_t, y_t = C_t h_t, evaluated exactly as y = (L * C B^T) (dt v)."""
    cumulative = decay.cumsum(dim=1).transpose(1, 2)
    length = values.shape[1]
    causal = torch.ones(length, length, dtype=torch.bool, device=values.device).tril()
    gaps = (cumulative[..., :, None] - cumulative[..., None, :]).masked_fill(
        ~causal, -torch.inf
    )
    weights = gaps.exp() * torch.einsum("bln,bsn->bls", c, b)[:, None]
    return torch.einsum("bhls,bshp->blhp", weights, values * dt[..., None])


class _Encoder(nn.Module):
    """EEGMamba's MixerModel: pre-norm Mamba2 blocks with an fp32 residual, flipped after each, then a final RMSNorm."""

    def __init__(
        self, *, width: int, layers: int, state_size: int, head_dimension: int
    ) -> None:
        super().__init__()
        self.norms = nn.ModuleList(_RMSNorm(width=width) for _ in range(layers))
        self.mixers = nn.ModuleList(
            _Mamba2(width=width, state_size=state_size, head_dimension=head_dimension)
            for _ in range(layers)
        )
        self.final_norm = _RMSNorm(width=width)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )

    def forward(self, *, hidden: Tensor) -> Tensor:
        residual: Tensor | None = None
        for norm, mixer in zip(self.norms, self.mixers, strict=True):
            residual = hidden.float() if residual is None else residual + hidden.float()
            hidden = mixer(u=norm(values=residual.to(hidden.dtype)))
            hidden, residual = hidden.flip(1), residual.flip(1)
        assert residual is not None
        return self.final_norm(values=(residual + hidden.float()).to(hidden.dtype))
