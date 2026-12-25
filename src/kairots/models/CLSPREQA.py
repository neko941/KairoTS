"""Predict seizures with a Mamba-BiLSTM backbone whose probability is scaled by a learned signal-quality score.

Title: CLSP-REQA: a real-time quality-aware closed-loop seizure prediction framework with Mamba-BiLSTM and confidence-gated intervention
Authors: Chen et al.
Venue: Frontiers in Neuroinformatics, 2026
DOI: 10.3389/fninf.2026.1888743
Preprint: arXiv:2606.00074
Code: none
ID: 810227
Family: Model > StateSpace, Model > Recurrent > Standard cell, Model > Convolutional > Over time
Tasks: Classification

A 10 s window `[B, S * P, C]` (16 channels, 200 Hz) is cut into `patches` patches of P samples per channel (Sec. 3.2).
The backbone embeds each patch with one shared Linear P -> d (Sec. 3.4.1) and encodes the `C * S` channel-major tokens with 12 Mamba blocks (Sec. 3.4.2).
A two-layer BiLSTM (hidden 128) concatenates its last forward and backward states (Sec. 3.4.3).
An MLP 256 -> 64 -> 1 with ReLU gives the logit of the seizure probability p (Eq 2).
REQA reads the same window in parallel: convolutions 16 -> 32 (width 9) and 32 -> 16 (width 5), each with BN and ReLU.
Average pooling to 32 steps, Linear 512 -> 64, dropout 0.3, ReLU and Linear 64 -> 1 then give the logit of the quality q (Eq 1).
ECLO fuses them into the confidence c (Eq 3): p above `high`, `p * q ** exponent` above `low`, else `min(p * q, ceiling)`.
The class scores are `[0, logit(c)]`, so AUROC ranks c and the predicted class is c against 0.5 (Sec. 3.8.3).
`components` is the paper's Table 7 ablation: "mamba", "bilstm", "linear" (c = p * q) and "eclo".

`loss_on` "p" trains on p alone, as Sec. 3.7 states, and fuses q only outside training.
REQA's weights then get no gradient and keep their initial values, although Sec. 3.3 calls the module trained end-to-end.
`loss_on` "c" trains on the fused c, so REQA learns (maintainer decision, 2026-12-26: both, default "p").

Gray areas, with no official code:
- d is never stated; 200 is the cited EEGMamba's (maintainer decision, 2026-12-26).
- That gives 4.08M parameters, not Table 11's 3.5M, and Fig. 7 shows 64 feature dimensions.
- The Mamba2 settings (state 64, head dimension 50) are the cited EEGMamba code's.
- "mamba" needs a readout the paper does not describe: here the tokens' mean, then the same MLP from width d.
- No dropout is named for the BiLSTM or the MLP, so they have none.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.EEGMambaEncoder import EEGMambaEncoder
from kairots.limits import check
from kairots.models.base import Dropout, Model


class CLSPREQA(Model):
    GROUP = ("StateSpace", "Recurrent > Standard cell", "Convolutional > Over time")
    TASKS = ("Classification",)

    @dataclass(kw_only=True)
    class Config(Dropout.Config):
        name: str = "CLSPREQA"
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
        # REQA's only.
        dropout: float = 0.3
        components: Literal["eclo", "linear", "bilstm", "mamba"] = "eclo"
        loss_on: Literal["p", "c"] = "p"
        # Eq 3's tiers.
        high: float = 0.8
        low: float = 0.5
        exponent: float = 1.5
        ceiling: float = 0.3

        def __post_init__(self) -> None:
            if self.num_classes != 2:
                raise ValueError("CLSPREQA predicts one seizure logit: num_classes 2")
            check(self)
            if self.input_length % self.patches:
                raise ValueError("CLSPREQA input_length must split into whole patches")
            if 2 * self.embedding % self.head_dimension:
                raise ValueError("CLSPREQA 2 * embedding must split into Mamba2 heads")
            if not 0 < self.low < self.high < 1:
                raise ValueError("CLSPREQA needs 0 < low < high < 1")
            if not 0 < self.ceiling < 1:
                raise ValueError("CLSPREQA ceiling must lie in (0, 1)")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.embed = nn.Linear(config.input_length // config.patches, config.embedding)
        self.encoder = EEGMambaEncoder(
            width=config.embedding,
            layers=config.mamba_layers,
            state_size=config.state_size,
            head_dimension=config.head_dimension,
        )
        self.lstm = (
            None
            if config.components == "mamba"
            else nn.LSTM(
                config.embedding,
                config.lstm_hidden,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
            )
        )
        self.classifier = nn.Sequential(
            nn.Linear(
                config.embedding if self.lstm is None else 2 * config.lstm_hidden, 64
            ),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.quality = (
            _REQA(channels=config.input_channels, dropout=config.dropout)
            if config.components in ("linear", "eclo")
            else None
        )

    def logits(self, *, batch_x: Tensor) -> tuple[Tensor, Tensor | None]:
        """Logits of p and q, `[B, 1]` each; q is None without REQA."""
        batch, length, channels = batch_x.shape
        patches = self.config.patches
        signal = batch_x.transpose(1, 2)
        # [B, C, S * P] -> [B, C, S, P] -> [B, C * S, d].
        windows = signal.reshape(batch, channels, patches, length // patches)
        tokens = self.encoder(hidden=self.embed(windows).flatten(1, 2))
        if self.lstm is None:
            summary = tokens.mean(dim=1)
        else:
            _, (hidden, _) = self.lstm(tokens)
            summary = torch.cat((hidden[-2], hidden[-1]), dim=1)
        # REQA also runs when only p is trained: its BN statistics follow the data.
        quality = None if self.quality is None else self.quality(signal=signal)
        return self.classifier(summary), quality

    def classification(self, *, batch_x: Tensor) -> Tensor:
        logit, quality = self.logits(batch_x=batch_x)
        if quality is not None and not (self.training and self.config.loss_on == "p"):
            logit = _fuse(probability=logit, quality=quality, config=self.config)
        return torch.cat((torch.zeros_like(logit), logit), dim=1)


class _REQA(nn.Module):
    """Eq 1: the logit of the quality score of `[B, C, L]`."""

    def __init__(self, *, channels: int, dropout: float) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(channels, 32, 9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 16, 5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32),
        )
        self.score = nn.Sequential(
            nn.Linear(16 * 32, 64), nn.Dropout(dropout), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, *, signal: Tensor) -> Tensor:
        return self.score(self.convolutions(signal).flatten(1))


def _fuse(*, probability: Tensor, quality: Tensor, config: CLSPREQA.Config) -> Tensor:
    """logit(c) from the logits of p and q, in log space so that confident windows keep their order."""
    log_p = functional.logsigmoid(probability.float())
    log_q = functional.logsigmoid(quality.float())
    q = quality.float().sigmoid()
    if config.components == "linear":
        log_c = log_p + log_q
    else:
        log_c = torch.where(
            q > config.low,
            log_p + config.exponent * log_q,
            (log_p + log_q).clamp(max=torch.tensor(config.ceiling).log().item()),
        )
    rest = (-torch.expm1(log_c)).clamp(min=torch.finfo(log_c.dtype).tiny)
    fused = log_c - rest.log()
    if config.components == "linear":
        return fused
    return torch.where(q > config.high, probability.float(), fused)
