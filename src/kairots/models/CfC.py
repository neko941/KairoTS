"""Classify irregular multivariate sequences with continuous-time recurrent dynamics.

Title: Closed-form Continuous-time Neural Models
Authors: Hasani et al.
Venue: Nature Machine Intelligence, 2022
DOI: 10.1038/s42256-022-00556-7
Preprint: none
Code: https://github.com/raminmh/CfC/tree/3ebaa0307a280c5a9ee8261fdf733ad9bd5636ad
ID: 66792
Family: Model > Recurrent
Tasks: Classification, Forecasting, Control

It appeared in Nature Machine Intelligence 4, 992-1003 (2022).
Original source: raminmh/CfC, `torch_cfc.py`.

Inputs are panels `[B, input_length, input_channels]`.
Channel 0 is time.
Remaining channels are measurements, with NaN for missing values.
Each variable carries its last observed value forward (0 before the first).
The cell reads those values, the observation mask and its hidden state.
A shared backbone feeds the paper's networks h (`network_h`, the official `ff1`) and g (`network_g`, `ff2`) and the time gate `time_a`, `time_b`.
`t` is the time elapsed since the previous row.
CfC is `x = tanh(network_h)·(1 - σ(time_a·t + time_b)) + tanh(network_g)·σ(time_a·t + time_b)`.
`cell` selects the paper's variants:
- "CfC" is the equation above.
- "noGate" drops the `1 - σ` gate: `x = tanh(network_h) + tanh(network_g)·σ(time_a·t + time_b)`.
- "CfS" is the closed-form solution: `x = -A·exp(-t·(|w_τ| + |network_h|))·network_h + A`.
- "mmRNN" runs an LSTM cell first; its output state is the CfC cell's hidden input.
Trailing rows with NaN in every channel are padding and do not update the state.
The last hidden state is mapped to class scores.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from kairots.models.base import Dropout, HiddenWidth, Model


class CfC(Model):
    GROUP = "Recurrent"
    TASKS = ("Classification",)
    # Reads NaN as unobserved (mask and carried-forward values).
    MASKS = True

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config, Dropout.Config):
        name: str = "CfC"
        head: str = "Classification"
        input_length: int = 203
        input_channels: int = 41
        num_classes: int = 2
        # "CfC", "noGate", "CfS" or "mmRNN".
        cell: str = "CfC"
        hidden: int = 256
        backbone_units: int = 64
        backbone_layers: int = 2
        # "silu", "relu", "tanh", "gelu" or "lecun".
        backbone_activation: str = "silu"
        # Backbone dropout, after every backbone layer but the first.
        dropout: float = 0.2
        # Xavier-uniform gain of the CfC cell's weight matrices.
        init_gain: float = 0.5

        def __post_init__(self) -> None:
            if self.cell not in ("CfC", "noGate", "CfS", "mmRNN"):
                raise ValueError("CfC cell is CfC, noGate, CfS or mmRNN")
            if self.backbone_activation not in ACTIVATIONS:
                raise ValueError(
                    f"CfC backbone_activation is one of {sorted(ACTIVATIONS)}"
                )
            if self.backbone_layers < 1:
                raise ValueError("CfC backbone_layers must be at least 1")
            if self.num_classes < 2:
                raise ValueError("num_classes must be at least 2")
            if self.input_channels < 2:
                raise ValueError("input_channels must be at least 2")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        # Carried-forward values and the observation mask.
        width = 2 * (config.input_channels - 1)
        hidden, units = config.hidden, config.backbone_units
        activation = ACTIVATIONS[config.backbone_activation]
        layers: list[nn.Module] = [nn.Linear(width + hidden, units), activation()]
        for _ in range(1, config.backbone_layers):
            layers += [
                nn.Linear(units, units),
                activation(),
                nn.Dropout(config.dropout),
            ]
        self.backbone = nn.Sequential(*layers)
        self.network_h = nn.Linear(units, hidden)
        if config.cell == "CfS":
            self.w_tau = nn.Parameter(torch.zeros(1, hidden))
            self.A = nn.Parameter(torch.ones(1, hidden))
        else:
            self.network_g = nn.Linear(units, hidden)
            self.time_a = nn.Linear(units, hidden)
            self.time_b = nn.Linear(units, hidden)
        for weight in self.parameters():
            if weight.dim() == 2:
                nn.init.xavier_uniform_(weight, gain=config.init_gain)
        if config.cell == "mmRNN":
            self.lstm_input = nn.Linear(width, 4 * hidden)
            self.lstm_recurrent = nn.Linear(hidden, 4 * hidden, bias=False)
            nn.init.xavier_uniform_(self.lstm_input.weight)
            nn.init.uniform_(self.lstm_input.bias, -0.1, 0.1)
            nn.init.orthogonal_(self.lstm_recurrent.weight)
        self.projection = nn.Linear(hidden, config.num_classes)

    def step(self, *, row: Tensor, hidden: Tensor, elapsed: Tensor) -> Tensor:
        shared = self.backbone(torch.cat((row, hidden), dim=1))
        if self.config.cell == "CfS":
            network_h = self.network_h(shared)
            decay = torch.exp(-elapsed * (self.w_tau.abs() + network_h.abs()))
            return -self.A * decay * network_h + self.A
        network_h = torch.tanh(self.network_h(shared))
        network_g = torch.tanh(self.network_g(shared))
        gate = torch.sigmoid(self.time_a(shared) * elapsed + self.time_b(shared))
        if self.config.cell == "noGate":
            return network_h + gate * network_g
        return network_h * (1.0 - gate) + gate * network_g

    def lstm(
        self, *, row: Tensor, hidden: Tensor, memory: Tensor
    ) -> tuple[Tensor, Tensor]:
        z = self.lstm_input(row) + self.lstm_recurrent(hidden)
        candidate, input_gate, forget_gate, output_gate = z.chunk(4, dim=1)
        memory = memory * torch.sigmoid(forget_gate + 1.0) + torch.tanh(
            candidate
        ) * torch.sigmoid(input_gate)
        return torch.tanh(memory) * torch.sigmoid(output_gate), memory

    def classification(self, *, batch_x: Tensor) -> Tensor:
        values = batch_x[:, :, 1:]
        observed = ~torch.isnan(values)
        time = batch_x[:, :, 0]
        valid_row = ~torch.isnan(time)
        batch_size, variables = values.shape[0], values.shape[2]
        hidden = values.new_zeros((batch_size, self.config.hidden))
        memory = torch.zeros_like(hidden)
        carried = values.new_zeros((batch_size, variables))
        # The first row has elapsed time 0.
        previous_time = time[:, 0].nan_to_num(nan=0.0)
        for index in range(batch_x.shape[1]):
            row_valid = valid_row[:, index]
            mask = observed[:, index]
            current_time = torch.where(row_valid, time[:, index], previous_time)
            elapsed = (current_time - previous_time)[:, None]
            carried = torch.where(mask, values[:, index], carried)
            row = torch.cat((carried, mask.to(values.dtype)), dim=1)
            proposed_hidden, proposed_memory = hidden, memory
            if self.config.cell == "mmRNN":
                proposed_hidden, proposed_memory = self.lstm(
                    row=row, hidden=hidden, memory=memory
                )
            proposed_hidden = self.step(
                row=row, hidden=proposed_hidden, elapsed=elapsed
            )
            hidden = torch.where(row_valid[:, None], proposed_hidden, hidden)
            memory = torch.where(row_valid[:, None], proposed_memory, memory)
            previous_time = current_time
        return self.projection(hidden)


class _LeCun(nn.Module):
    """LeCun's scaled tanh, `1.7159·tanh(0.666·x)`."""

    def forward(self, values: Tensor) -> Tensor:  # positional: nn.Module call.
        return 1.7159 * torch.tanh(0.666 * values)


ACTIVATIONS = {
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "lecun": _LeCun,
}
