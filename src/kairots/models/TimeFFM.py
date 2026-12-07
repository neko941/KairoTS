"""Forecast across domains that cannot share data, with a frozen language model as the backbone.

Title: Time-FFM: Towards LM-Empowered Federated Foundation Model for Time Series Forecasting
Authors: Liu et al.
Venue: NeurIPS 2024
DOI: 10.52202/079017-2996
Preprint: arXiv:2405.14252v4
Code: https://github.com/yuppielqx/Time-FFM/tree/cd9b90c52366100ab91dbbf15861b501ca7fdd26
ID: 1750
Family: Model > Transformer
Tasks: Forecasting

The paper links only an anonymous artifact; the Code link is the public reference repository.

Paper to code:

- Each window is normalized per channel (mean, population std + 1e-5) and the forecast is de-normalized (official `RevIN`).
- Channel independence: every channel is patched on its own, and the batch is folded into the channel axis.
- Modality Alignment: non-overlapping or strided patches of `patch_length` with `stride`, then `Linear(patch_length, d_model)`.
- Prompt Adaption: the GPT-2 token embedding matrix `E` (V, d_model) is projected to `prototypes` text prototypes.
  The projection is a linear map along the vocabulary axis (official `mapping_layer`).
  Per head, the prototypes query the patch tokens (the paper's orientation; the official code swaps the roles).
  Attention is softmax-normalized over the patches, and the summed response selects the top `prompt_tokens` prototypes.
  The selected prototypes are gathered and an output projection turns them into prompt tokens.
- The prompts precede the patch tokens; the frozen GPT-2 (`encoder_layers` layers) encodes them, and the patch positions are read out.
- Prediction Head: the patch representations of each channel are flattened and mapped to the horizon; the head is local to a node.

The global encoder sits under `shared.` (alignment, prototype projection, prompt attention, prompt out-projection); the `TimeFFM` strategy sends only those.
The GPT-2 weights are frozen and are excluded from the state dict, so they are never sent or averaged.

Ablations:

- `prompt=False` (Appendix A.2): patch tokens only.
- `personalized_head=False` (Appendix A.4): the head is shared and aggregated too.
- `communicate=False` (Appendix A.6): no sharing, each node trains alone.
- `encoder_layers=12` (Appendix C.2): the full GPT-2 depth.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.RevIN import RevIN
from kairots.models.base import Model

SHARED = "shared."
BACKBONE = "backbone."


class TimeFFM(Model):
    GROUP = "Transformer"
    TASKS = ("Forecasting",)
    COVARIATES = ()

    @dataclass(kw_only=True)
    class Config:
        """Vaswani et al.: d_model embedding width; 0 infers it from the GPT-2 backbone."""

        name: str = "TimeFFM"
        head: str = "Forecasting"
        input_length: int = 96
        output_length: int = 96
        input_channels: int = 7
        output_channels: int = 7
        patch_length: int = 16
        stride: int = 16
        # "gpt2" is the released checkpoint; 0 infers the width from the backbone.
        backbone: str = "gpt2"
        encoder_layers: int = 6
        d_model: int = 0
        prototypes: int = 100
        prompt_tokens: int = 12
        attention_heads: int = 8
        embedding_dropout: float = 0.3
        attention_dropout: float = 0.1
        head_dropout: float = 0.1
        use_normalization: bool = True
        prompt: bool = True

        def __post_init__(self) -> None:
            if (
                min(
                    self.input_length,
                    self.output_length,
                    self.input_channels,
                    self.output_channels,
                    self.patch_length,
                    self.stride,
                    self.encoder_layers,
                    self.prototypes,
                    self.prompt_tokens,
                    self.attention_heads,
                )
                < 1
                or self.d_model < 0
                or self.output_channels > self.input_channels
            ):
                raise ValueError(
                    "TimeFFM dimensions must be positive, d_model >= 0, outputs <= inputs"
                )
            if (
                self.input_length < self.patch_length
                or self.prompt_tokens > self.prototypes
            ):
                raise ValueError(
                    "TimeFFM needs input_length >= patch_length and prompt_tokens <= prototypes"
                )

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.backbone = self._load_backbone(
            name=config.backbone, layers=config.encoder_layers
        )
        width = config.d_model or self.backbone.width
        if width % config.attention_heads:
            raise ValueError("TimeFFM d_model must divide evenly across heads")
        self.d_model = width
        self.patches = (config.input_length - config.patch_length) // config.stride + 1
        vocab = self.backbone.vocab
        self.shared = _Shared(config=config, width=width, vocab=vocab)
        self.head = nn.Linear(self.patches * width, config.output_length)
        self.head_dropout = nn.Dropout(config.head_dropout)
        self.revin = RevIN(input_channels=config.input_channels)

    def load_state_dict(  # positional: matches nn.Module.load_state_dict.
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        """Load a state without the frozen backbone, which is never transmitted."""
        outcome = super().load_state_dict(state_dict, strict=False, assign=assign)
        if strict:
            missing = [
                key for key in outcome.missing_keys if not key.startswith(BACKBONE)
            ]
            if missing or outcome.unexpected_keys:
                raise RuntimeError(
                    f"Error(s) in loading state_dict for {type(self).__name__}: "
                    f"missing {missing}, unexpected {outcome.unexpected_keys}"
                )
        return outcome

    @staticmethod
    def _load_backbone(*, name: str, layers: int) -> _FrozenBackbone:
        """Frozen GPT-2 with its first `layers` blocks; tests replace this loader."""
        try:
            from transformers import GPT2Model
        except ImportError as error:
            raise ImportError(
                "TimeFFM needs the 'transformers' package; install 'kairots[llm]'"
            ) from error
        model = GPT2Model.from_pretrained(name)
        model.h = nn.ModuleList(list(model.h)[:layers])
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return _FrozenBackbone(model=model)

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        history = batch_x[:, : config.input_length, : config.input_channels]
        if config.use_normalization:
            history = self.revin(features=history, mode="norm")
        batch, _, channels = history.shape
        outputs = config.output_channels
        # Channel independence: [batch * outputs, length].
        series = history[..., :outputs].permute(0, 2, 1).flatten(0, 1)
        patches = self.shared.alignment(self._split(series=series))
        patches = functional.dropout(
            patches, self.config.embedding_dropout, self.training
        )
        if self.shared.prompt is not None:
            prompts = self.shared.prompt(
                patches=patches, embedding=self.backbone.embedding()
            )
            patches = torch.cat((prompts, patches), dim=1)
        hidden = self.backbone(inputs_embeds=patches)
        if config.prompt:
            hidden = hidden[:, config.prompt_tokens :]
        forecast = self.head_dropout(
            self.head(hidden.reshape(batch * outputs, -1))
        ).reshape(batch, outputs, config.output_length)
        forecast = forecast.permute(0, 2, 1)
        if config.use_normalization:
            forecast = self.revin(
                features=forecast, mode="denorm", output_channels=outputs
            )
        return forecast

    def _split(self, *, series: Tensor) -> Tensor:
        """Patches of [batch * outputs, length] with right zero padding to the last stride."""
        length = series.shape[-1]
        needed = (self.patches - 1) * self.config.stride + self.config.patch_length
        if needed > length:
            series = functional.pad(series, (0, needed - length))
        return series.unfold(-1, self.config.patch_length, self.config.stride)


class _Shared(nn.Module):
    """Alignment and, when enabled, prompt adaption: what nodes share."""

    def __init__(self, *, config: TimeFFM.Config, width: int, vocab: int) -> None:
        super().__init__()
        self.alignment = nn.Linear(config.patch_length, width)
        self.prompt = (
            _Prompt(config=config, width=width, vocab=vocab) if config.prompt else None
        )


class _Prompt(nn.Module):
    """Prototype projection and prompt attention that turns prototypes into prompt tokens."""

    def __init__(self, *, config: TimeFFM.Config, width: int, vocab: int) -> None:
        super().__init__()
        self.prototype_projection = nn.Linear(vocab, config.prototypes)
        self.attention = _PromptAttention(config=config, width=width)

    def forward(self, *, patches: Tensor, embedding: Tensor) -> Tensor:
        """Prompt tokens [batch * outputs, tokens, width] selected per head."""
        # Official mapping_layer: a linear map along the vocabulary axis.
        text = self.prototype_projection(embedding.transpose(0, 1)).transpose(0, 1)
        return self.attention(prototypes=text, patches=patches)


class _PromptAttention(nn.Module):
    """Prototypes query the patches; the top responses are gathered per head."""

    def __init__(self, *, config: TimeFFM.Config, width: int) -> None:
        super().__init__()
        self.prototypes = config.prototypes
        self.tokens = config.prompt_tokens
        self.heads = config.attention_heads
        self.width = width
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(self, *, prototypes: Tensor, patches: Tensor) -> Tensor:
        values = self.key(prototypes).reshape(
            self.prototypes, self.heads, self.width // self.heads
        )
        queries = self.query(patches).reshape(
            patches.shape[0], patches.shape[1], self.heads, self.width // self.heads
        )
        scores = torch.einsum("phc,blhc->bphl", values, queries) / (
            (self.width // self.heads) ** 0.5
        )
        attention = self.dropout(torch.softmax(scores, dim=-1))
        response = attention.sum(dim=-1).permute(0, 2, 1)
        indices = torch.topk(response, self.tokens, dim=-1).indices
        batch = patches.shape[0]
        selections = torch.stack(
            [values[:, head][indices[:, head]] for head in range(self.heads)],
            dim=1,
        )
        prompt = selections.permute(0, 2, 1, 3).reshape(batch, self.tokens, self.width)
        return self.output(prompt)


class _FrozenBackbone(nn.Module):
    """A frozen pretrained encoder that keeps its weights out of the state dict.

    KairoTS replaces client state every round, so enumerating frozen weights would send them to every client every round.
    They are reloaded from the checkpoint per process instead.
    """

    def __init__(self, *, model: nn.Module) -> None:
        super().__init__()
        self.model: Any = model
        config: Any = self.model.config
        self.width = int(config.n_embd)
        self.vocab = int(config.vocab_size)

    def forward(self, *, inputs_embeds: Tensor) -> Tensor:
        return self.model(inputs_embeds=inputs_embeds).last_hidden_state

    def embedding(self) -> Tensor:
        return self.model.get_input_embeddings().weight

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Tensor]:
        return {}

    # positional: torch's state-dict reload hook passes the arguments positionally.
    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        return None
