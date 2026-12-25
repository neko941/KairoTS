"""EEGMamba's encoder: pre-norm Mamba2 blocks over one token sequence, flipped after every block.

Title: EEGMamba: An EEG foundation model with Mamba
Authors: Wang et al.
Venue: Neural Networks, 2025
DOI: 10.1016/j.neunet.2025.107816
Preprint: none
Code: https://github.com/wjq-learning/EEGMamba/tree/dbc83fa072744201e8897aeb9f65007b952ad323
Code: https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa
ID: none
Family: Layer
Tasks: Classification

Only the encoder, without EEGMamba's patch embedding or pretrained weights.
Mamba2 uses an optional Triton selective scan on CUDA and falls back to exact pure-PyTorch quadratic evaluation on CPU or under dispatch modes.
Kaiming-normal (fan-out) initialization covers the Linear and Conv1d weights, as in the official code.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.kernels.mamba2 import selective_scan


class EEGMambaEncoder(nn.Module):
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
        scanned = selective_scan(
            values=heads, dt=dt, decay=decay, b=b.float(), c=c.float()
        )
        scanned = (scanned + heads * self.D.float()[:, None]).reshape(
            batch, length, self.inner
        )
        gated = scanned * functional.silu(gate.float())
        return self.out_proj(self.norm(values=gated.to(u.dtype)))
