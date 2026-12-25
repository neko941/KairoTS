"""Cluster similar channels and give each cluster its own output layer on a forecasting backbone.

Title: From Similarity to Superiority: Channel Clustering for Time Series Forecasting
Authors: Chen et al.
Venue: Advances in Neural Information Processing Systems, 2024
DOI: none
Preprint: arXiv:2404.01340v2
Code: https://github.com/Graph-and-Geometric-Learning/TimeSeriesCCM/tree/e4769baa7f8457358eb9b4614af2de1fbfba2257
ID: 2267
Family: Model > Clustering
Tasks: Forecasting

CCM is a channel strategy added to a `backbone`; the paper uses DLinear, TSMixer, PatchTST and TimesNet.
`settings` holds the backbone's own fields; lengths and channel counts come from the data.
The paper is published, so the defaults follow it; the official code fills what the paper does not name.
The official repository has no licence, so nothing is copied from it.

Paper to code:

- The window is normalized per channel with RevIN before every other step (`revin`); the backbone's own RevIN is off.
- `_Assigner` embeds each channel with `mlp_layers` linear layers of width `hidden` and compares it with the cluster embeddings by cosine.
  The probabilities p are the softmax of cosine / `assignment_temperature` over the clusters (0.05 in the code).
- The membership M is a relaxed Bernoulli sample of p with `membership_temperature` (0.07 in the code).
- In training, masked cross-attention from the clusters to the channel embeddings gives the prototypes (Eq. 3).
  They replace the cluster embeddings for the next step and stay fixed in evaluation.
- Cluster loss: -Tr(M^T S M) + Tr((I - M M^T) S), with S = exp(-||Xi - Xj||^2 / (2 `sigma`^2)) on the normalized window.
  It is exposed as `additional_loss`, times `cluster_loss_weight`, which the Gradient learner adds in training.
- Cluster-aware feed-forward (`_ClusterLinear`): the backbone's last channel-wise linear layer becomes one layer per cluster, weighted by p.
  These are the seasonal and trend maps of DLinear, the temporal projection of TSMixer and the flatten head of PatchTST.
  TimesNet ends in a map across channels, so its map from the window to window plus horizon is clustered, on the channels before the embedding, as in the code.

Differences between paper and official code:

- The paper assigns clusters per window (`assignment: "window"`); the code averages the cosines over the batch (`"batch"`).
  A forecast then depends on its batch.
- The paper clusters only the output layer of TSMixer; the code also clusters its time mixing (`cluster_time_mixing`).
- The code multiplies the softmax of the prototype attention by M without renormalizing, so its prototypes shrink with the sampled mask.
  Eq. 3 normalizes after the mask, as here.
- The code scales S by its largest distance, adds an entropy term to the loss and permutes the channels of every batch.
  The paper does not, and neither does this model.
- The code runs DLinear and TSMixer without RevIN (`revin: false`).

Not settled by paper or code:

- The paper names learnable W_Q, W_K and W_V in the cross-attention, but the prototypes only act on the next step, so no loss reaches them.
  The code has no such weights, and neither has this model.
- The prototypes of the windows in a batch are averaged into one set.
- The activation between two linear layers of the channel embedding is not stated, so `mlp_layers: 2` needs an explicit `mlp_activation`.

Clustering the samples of a batch for univariate series, and the random and k-means assignments of the ablation, are not included.
"""

import math
from dataclasses import dataclass, field, fields
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from kairots.layers.RevIN import RevIN
from kairots.limits import Range, check
from kairots.models.base import HiddenWidth, Model
from kairots.registry import get


class CCM(Model):
    GROUP = "Clustering"
    TASKS = ("Forecasting",)

    @dataclass(kw_only=True)
    class Config(HiddenWidth.Config):
        """Chen et al.: clusters, channel embedding width and cluster loss."""

        name: str = "CCM"
        head: str = "Forecasting"
        backbone: Literal["DLinear", "TSMixer", "PatchTST", "TimesNet"] = "DLinear"
        settings: dict[str, Any] = field(default_factory=dict)
        input_length: Annotated[int, Range(low=1)] = 336
        output_length: Annotated[int, Range(low=1)] = 96
        input_channels: Annotated[int, Range(low=1)] = 7
        # Number of clusters; 0 takes `cluster_ratio` of the channels instead.
        clusters: Annotated[int, Range(low=0)] = 2
        cluster_ratio: Annotated[float, Range(low=0, high=1)] = 0.3
        hidden: Annotated[int, Range(low=1)] = 128
        mlp_layers: Literal[1, 2] = 1
        mlp_activation: Literal["none", "relu", "gelu"] = "none"
        assignment: Literal["window", "batch"] = "window"
        assignment_temperature: Annotated[float, Range(low=0, low_open=True)] = 0.05
        membership_temperature: Annotated[float, Range(low=0, low_open=True)] = 0.07
        attention_dropout: Annotated[float, Range(low=0, high=1, high_open=True)] = 0.1
        sigma: Annotated[float, Range(low=0, low_open=True)] = 5.0
        cluster_loss_weight: Annotated[float, Range(low=0)] = 0.3
        cluster_time_mixing: bool = False
        revin: bool = True

        def __post_init__(self) -> None:
            check(self)
            if (self.mlp_layers == 2) != (self.mlp_activation != "none"):
                raise ValueError(
                    "CCM mlp_layers 2 needs mlp_activation relu or gelu: neither the "
                    "paper nor the official code names it; mlp_layers 1 has none"
                )
            if self.cluster_time_mixing and self.backbone != "TSMixer":
                raise ValueError("CCM cluster_time_mixing needs the TSMixer backbone")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config = config
        self.clusters = config.clusters or max(
            1, math.ceil(config.input_channels * config.cluster_ratio)
        )
        self.revin = (
            RevIN(input_channels=config.input_channels, affine=True, detach_scale=True)
            if config.revin
            else None
        )
        self.assigner = _Assigner(config=config, clusters=self.clusters)
        self.backbone = _BACKBONES[config.backbone](
            config=config, clusters=self.clusters
        )
        self.cluster_probability: Tensor | None = None
        self.additional_loss: Tensor | None = None

    def forecasting(self, *, batch_x: Tensor) -> Tensor:
        config = self.config
        if self.revin is not None:
            batch_x = self.revin(features=batch_x, mode="norm")
        series = batch_x.transpose(1, 2)
        embeddings, probability = self.assigner(series=series)
        self.cluster_probability = probability
        self.additional_loss = None
        if self.training:
            logits = _relaxed_bernoulli_logits(
                probability=probability, temperature=config.membership_temperature
            )
            self.assigner.update(embeddings=embeddings, logits=logits)
            self.additional_loss = config.cluster_loss_weight * _cluster_loss(
                series=series, membership=torch.sigmoid(logits), sigma=config.sigma
            )
        forecast = self.backbone(batch_x=batch_x, probability=probability)
        if self.revin is not None:
            forecast = self.revin(features=forecast, mode="denorm")
        return forecast


class _Assigner(nn.Module):
    """Channel embeddings, cluster probabilities and the prototype update."""

    def __init__(self, *, config: CCM.Config, clusters: int) -> None:
        super().__init__()
        self.config = config
        self.mlp = nn.Sequential(nn.Linear(config.input_length, config.hidden))
        if config.mlp_layers == 2:
            self.mlp.append(nn.ReLU() if config.mlp_activation == "relu" else nn.GELU())
            self.mlp.append(nn.Linear(config.hidden, config.hidden))
        prototypes = torch.empty(clusters, config.hidden)
        nn.init.kaiming_uniform_(prototypes, a=math.sqrt(5))
        # Replaced by attention in training, never by the optimizer.
        self.prototypes: Tensor
        self.register_buffer("prototypes", prototypes)
        self.dropout = nn.Dropout(config.attention_dropout)

    def forward(self, *, series: Tensor) -> tuple[Tensor, Tensor]:
        """[batch, channels, time] to embeddings and [batch or 1, channels, clusters]."""
        embeddings = self.mlp(series)
        cosine = functional.normalize(embeddings, dim=-1) @ functional.normalize(
            self.prototypes, dim=-1
        ).transpose(0, 1)
        if self.config.assignment == "batch":
            cosine = cosine.mean(dim=0, keepdim=True)
        return embeddings, torch.softmax(
            cosine / self.config.assignment_temperature, dim=-1
        )

    @torch.no_grad()
    def update(self, *, embeddings: Tensor, logits: Tensor) -> None:
        """Replace the prototypes by Normalize(exp(C H^T / sqrt(d)) * M^T) H, averaged over the batch."""
        scores = self.prototypes @ embeddings.transpose(1, 2)
        scores = scores / math.sqrt(self.config.hidden)
        # exp(s) * M normalized over the channels is softmax(s + log M).
        weights = torch.softmax(
            scores + functional.logsigmoid(logits).transpose(1, 2), dim=-1
        )
        self.prototypes.copy_((self.dropout(weights) @ embeddings).mean(dim=0))


class _ClusterLinear(nn.Module):
    """One linear layer per cluster on [batch, channels, features], weighted by the cluster probabilities."""

    def __init__(self, *, in_features: int, out_features: int, clusters: int) -> None:
        super().__init__()
        self.linears = nn.ModuleList(
            nn.Linear(in_features, out_features) for _ in range(clusters)
        )
        # Set before each backbone pass, since the backbone calls this layer with its input alone.
        self.probability: Tensor | None = None

    def forward(self, series: Tensor) -> Tensor:  # positional: nn.Module call.
        if self.probability is None:
            raise RuntimeError("CCM cluster layers need the cluster probabilities")
        outputs = torch.stack([linear(series) for linear in self.linears], dim=-1)
        return (outputs @ self.probability.unsqueeze(-1)).squeeze(-1)


class _Backbone(nn.Module):
    """A forecasting model whose channel-wise output layer is replaced by `_ClusterLinear`."""

    def __init__(self, *, config: CCM.Config, clusters: int) -> None:
        super().__init__()
        self.model = self.build(config=config, clusters=clusters)
        self.cluster_layers = [
            module
            for module in self.model.modules()
            if isinstance(module, _ClusterLinear)
        ]

    @staticmethod
    def build(*, config: CCM.Config, clusters: int) -> Model:
        raise NotImplementedError

    def forward(self, *, batch_x: Tensor, probability: Tensor) -> Tensor:
        for layer in self.cluster_layers:
            layer.probability = probability
        return self.forecast(batch_x=batch_x)

    def forecast(self, *, batch_x: Tensor) -> Tensor:
        return self.model(batch_x=batch_x)


class _DLinear(_Backbone):
    @staticmethod
    def build(*, config: CCM.Config, clusters: int) -> Model:
        model = _model(config=config)
        layer = dict(in_features=config.input_length, out_features=config.output_length)
        model.body.linear_seasonal[0] = _ClusterLinear(**layer, clusters=clusters)
        model.body.linear_trend[0] = _ClusterLinear(**layer, clusters=clusters)
        return model


class _TSMixer(_Backbone):
    @staticmethod
    def build(*, config: CCM.Config, clusters: int) -> Model:
        model = _model(config=config)
        length = config.input_length
        if config.cluster_time_mixing:
            for layer in model.encoder:
                setattr(
                    layer,
                    "time_linear",
                    _ClusterLinear(
                        in_features=length, out_features=length, clusters=clusters
                    ),
                )
        setattr(
            model,
            "head",
            _ClusterLinear(
                in_features=length, out_features=config.output_length, clusters=clusters
            ),
        )
        return model


class _PatchTST(_Backbone):
    @staticmethod
    def build(*, config: CCM.Config, clusters: int) -> Model:
        model = _model(config=config)
        inner = model.config
        parts = (
            (model.trend, model.residual) if inner.decomposition else (model.backbone,)
        )
        for part in parts:
            part.head[0] = _ClusterLinear(
                in_features=inner.d_model * part.patches,
                out_features=config.output_length,
                clusters=clusters,
            )
        return model


class _TimesNet(_Backbone):
    @staticmethod
    def build(*, config: CCM.Config, clusters: int) -> Model:
        model = _model(config=config)
        model.head.predict_linear = _ClusterLinear(
            in_features=config.input_length,
            out_features=config.input_length + config.output_length,
            clusters=clusters,
        )
        return model

    def forecast(self, *, batch_x: Tensor) -> Tensor:
        """TimesNet with the time extension on the channels, before the embedding."""
        model: Any = self.model
        body, head = model.body, model.head
        extended = head.predict_linear(batch_x.transpose(1, 2)).transpose(1, 2)
        features = body.transform(features=body.embed(batch_x=extended))
        return head.projection(features)[:, -head.output_length :]


_BACKBONES = {
    "DLinear": _DLinear,
    "TSMixer": _TSMixer,
    "PatchTST": _PatchTST,
    "TimesNet": _TimesNet,
}


def _model(*, config: CCM.Config) -> Any:
    """The backbone model, with the shapes of the data and without its own RevIN."""
    model_type = get(category="models", name=config.backbone)
    declared = {item.name for item in fields(model_type.Config)}
    # CCM sets these: the shapes, one normalization, and one output layer to replace.
    fixed = {
        "input_length": config.input_length,
        "output_length": config.output_length,
        "input_channels": config.input_channels,
        "output_channels": config.input_channels,
        "revin": False,
        "individual": False,
    }
    refused = config.settings.keys() & (fixed.keys() | {"name", "head"})
    unknown = config.settings.keys() - declared
    if refused or unknown:
        raise ValueError(
            f"CCM settings for {config.backbone} cannot hold {sorted(refused | unknown)}"
        )
    values = {name: value for name, value in fixed.items() if name in declared}
    return model_type(config=model_type.Config(**values, **config.settings))


def _cluster_loss(*, series: Tensor, membership: Tensor, sigma: float) -> Tensor:
    """-Tr(M^T S M) + Tr((I - M M^T) S), averaged over the windows."""
    distance = torch.cdist(series.detach(), series.detach()).square()
    similarity = torch.exp(-distance / (2 * sigma**2))
    if membership.shape[0] == 1:
        similarity = similarity.mean(dim=0, keepdim=True)
    within = torch.einsum("bik,bij,bjk->b", membership, similarity, membership)
    total = torch.einsum("bii->b", similarity)
    # Tr(M M^T S) equals Tr(M^T S M).
    return (total - 2 * within).mean()


def _relaxed_bernoulli_logits(*, probability: Tensor, temperature: float) -> Tensor:
    """Logits of a relaxed Bernoulli sample; the sigmoid gives the membership."""
    epsilon = 1e-10
    uniform = torch.rand_like(probability).clamp(1e-6, 1 - 1e-6)
    noise = torch.log(uniform) - torch.log1p(-uniform)
    logits = torch.log(probability + epsilon) - torch.log(1 - probability + epsilon)
    return (logits + noise) / temperature
