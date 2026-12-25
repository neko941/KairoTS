"""Pretrain one foundation model over clients whose datasets differ.

Title: FeDaL: Federated Dataset Learning for General Time Series Foundation Models
Authors: Chen et al.
Venue: International Conference on Learning Representations, 2026
DOI: none
Preprint: arXiv:2508.04045v2
Code: https://github.com/shengchaochen82/FeDaL/tree/fe0215a82a536cd9bc7a7a2aa889690c0c61a308
ID: 2024
Family: Traditional
Tasks: Forecasting
OpenReview: https://openreview.net/forum?id=HK6t5x5gJq

Each dataset is a client, and the clients train a masked-patch model together from scratch.
Two parts remove what is particular to one dataset.

**On the client** (Domain Bias Elimination, `use_bias`), the tokens before the head are split into a trend and a seasonal part.
The mean of each, times a trained scale, gives the client's bias `b`.
The head reads the tokens plus `b`, and the loss adds `alignment_weight` times the squared distance from `b` to the server's bias.
The server's bias is the mean of the clients' moving averages of `b` (`momentum`).
A warm-up epoch on every client, whose weights are thrown away, gives the first one.
The bias only serves training: the shared model is used without it.

**On the server** (Global Bias Elimination), three steps follow the average of the client models:

- `use_correction` keeps the sum of all past client drifts and moves the average by it (`correction`, the paper's beta).
- `use_coreset` fine-tunes the model on small synthetic sets that the clients upload.
- The result is `fusion` of the corrected model plus `1 - fusion` of the fine-tuned one.

A client's synthetic set starts as noise and learns to give the model the same gradient as a batch of real windows.
Noise on its Fourier amplitudes then hides detail, and `alignment` brings it back near the batch:

- `"latent"` matches the mean tokens (the paper's appendix).
- `"gradient"` matches the gradient again (Eq. 8 as printed).
- `"output"` matches the mean reconstruction (the code).

`reference` selects the paper or the published code where they differ:

| Step | `"paper"` | `"code"` |
|---|---|---|
| Trend and seasonal part | moving average with repeated edges; the rest | moving average, zero at the edges; mean of each phase of the rest |
| Bias | one vector, the mean over windows and patches | one vector per patch position, the mean over windows |
| Penalty | squared norm | half the mean square |
| Average of the client models | weighted by windows | unweighted |
| Correction | sum of the drifts | sum of the drifts over the number of all clients |
| Fourier transform | over the whole window | over each patch |
| BatchNorm statistics | averaged | each client keeps its own |

Every channel is a window of its own, so the clients' datasets may differ in their channels.

As printed in the paper, the correction adds every client's whole update to the average.
The step therefore grows with the number of clients; the code's division removes that.

The paper's ablations are `alignment_weight: 0`, `use_bias: false`, `use_coreset: false`, `use_correction: false`, and the last two together.
The defaults are the paper's settings for representation learning.
"""

from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

from kairots.layers.SeriesDecomposition import decompose
from kairots.limits import Range, check
from kairots.registry import get
from kairots.runtime.contracts import Job, Message, Result
from kairots.runtime.device import execution_device
from kairots.runtime.seeds import derive_seed
from kairots.strategies.Traditional import Traditional
from kairots.tasks.MaskedPatches import MaskedPatches

BIAS = "fedal.bias"
CORESET = "fedal.coreset"
WARM_UP = "warm-up"
STATISTICS = ("running_mean", "running_var", "num_batches_tracked")


class FeDaL(Traditional):
    GROUP = "Federated"
    TASKS = ("MaskedPatches",)
    MODELS = ("FeDaL",)
    # The bias and the synthetic sets need the gradients of one shared model.
    REQUIRES = {"learner.name": ("Gradient",)}

    @dataclass(kw_only=True)
    class Config(Traditional.Config):
        name: str = "FeDaL"
        join_ratio: float = 0.7
        reference: Literal["paper", "code"] = "paper"
        use_bias: bool = True
        use_correction: bool = True
        use_coreset: bool = True
        # The paper's tau, mu, lambda, beta and alpha.
        period: Annotated[int, Range(low=2)] = 4
        momentum: Annotated[float, Range(low=0.0, high=1.0)] = 0.2
        alignment_weight: Annotated[float, Range(low=0.0)] = 0.01
        correction: Annotated[float, Range(low=0.0, low_open=True)] = 0.1
        fusion: Annotated[float, Range(low=0.0, high=1.0)] = 0.7
        coreset_size: Annotated[int, Range(low=1)] = 1024
        coreset_steps: Annotated[int, Range(low=0)] = 5
        coreset_learning_rate: float = 0.005
        alignment: Literal["latent", "gradient", "output"] = "latent"
        alignment_learning_rate: float = 0.005
        # official code: the paper names no noise strength.
        noise_scale: Annotated[float, Range(low=0.0)] = 0.05
        server_epochs: Annotated[int, Range(low=0)] = 5
        server_learning_rate: float = 0.01
        # official code: the paper describes no more of the server's training.
        server_batch_size: Annotated[int, Range(low=1)] = 256
        server_mask_ratio: Annotated[
            float, Range(low=0.0, low_open=True, high=1.0, high_open=True)
        ] = 0.05
        server_gradient_norm: Annotated[float, Range(low=0.0)] = 1.0

        def __post_init__(self) -> None:
            check(self)
            if self.reference == "code" and self.period % 2:
                raise ValueError("FeDaL period must be even with reference 'code'")

    def __init__(self, *, config: Config) -> None:
        super().__init__(config=config)
        self.config: FeDaL.Config = config
        self.experiment: Any = None
        # Server state, checkpointed with the strategy.
        self.current_iteration = 0
        self.population = 0
        self.initial: dict[str, Tensor] = {}
        self.bias: Tensor | None = None
        self.drift: dict[str, Tensor] = {}

    @staticmethod
    def validate(*, experiment: Any) -> None:
        if experiment.client_model is not None:
            raise ValueError("FeDaL needs one model architecture for every client")

    def setup(self, *, experiment: Any) -> None:
        self.experiment = experiment

    # Client side.

    @dataclass(kw_only=True)
    class Client(Traditional.Client):
        config: "FeDaL.Config"
        warm_up: bool
        received: Tensor | None
        # The trained scales and the moving averages, trend first.
        scales: Tensor | None = None
        averages: Tensor | None = None
        bias: Tensor | None = None
        coreset: Tensor | None = None

        def build_optimizer(self, *, learner: Any, model: nn.Module) -> Any:
            optimizer = learner.optimizer(model=model)
            if self.config.use_bias:
                shape = bias_shape(model=model, reference=self.config.reference)
                device = next(model.parameters()).device
                kept, averages = self.scales, self.averages
                self.scales = (
                    torch.ones(2, *shape) if kept is None else kept.clone()
                ).to(device)
                self.averages = (
                    torch.zeros(2, *shape) if averages is None else averages.clone()
                ).to(device)
                self.scales.requires_grad_(True)
                optimizer.add_param_group({"params": [self.scales]})
            return optimizer

        def state_extra(self) -> dict[str, Any]:
            if self.scales is None or self.averages is None:
                return {}
            return {
                "scales": self.scales.detach().cpu(),
                "averages": self.averages.cpu(),
            }

        def shift(  # positional: a forward pre-hook of torch.
            self, module: nn.Module, arguments: tuple[Tensor]
        ) -> Tensor:
            """The head's input plus the client's bias, which it also records."""
            assert self.scales is not None and self.averages is not None
            (tokens,) = arguments
            code = self.config.reference == "code"
            split = phase_decompose if code else moving_decompose
            trend, seasonal = split(tokens=tokens, period=self.config.period)
            axes = (0, 1) if code else (0, 1, 2)
            parts = torch.stack([trend.mean(axes), seasonal.mean(axes)]) * self.scales
            with torch.no_grad():
                self.averages.lerp_(parts.detach(), self.config.momentum)
            self.bias = parts.sum(0)
            return tokens + self.bias

        def proximal_term(
            self, *, model: nn.Module, reference_parameters: dict[str, Tensor]
        ) -> Tensor:
            if self.bias is None or self.received is None:
                return torch.zeros((), device=next(model.parameters()).device)
            square = (self.bias - self.received.to(self.bias.device)).square()
            penalty = (
                0.5 * square.mean() if self.config.reference == "code" else square.sum()
            )
            return self.config.alignment_weight * penalty

        def fit(
            self,
            *,
            learner: Any,
            model: Any,
            optimizer: Any,
            batches: Any,
            epochs: int,
            device: Any,
            loss_function: Any,
            reference_parameters: dict[str, Tensor],
        ) -> float:
            hook = (
                model.head_dropout.register_forward_pre_hook(self.shift)
                if self.config.use_bias
                else None
            )
            loss = super().fit(
                learner=learner,
                model=model,
                optimizer=optimizer,
                batches=batches,
                epochs=1 if self.warm_up else epochs,
                device=device,
                loss_function=loss_function,
                reference_parameters=reference_parameters,
            )
            if hook is not None:
                hook.remove()
            if self.config.use_coreset and not self.warm_up:
                real = sample(batches=batches, size=self.config.coreset_size)
                self.coreset = distill(
                    model=model, real=real.to(device), config=self.config
                ).cpu()
            return loss

    def build_downlink(
        self, *, global_params: dict[str, Tensor], client_id: int
    ) -> Message:
        message = super().build_downlink(
            global_params=global_params, client_id=client_id
        )
        if self.bias is not None:
            message.tensors = {**global_params, BIAS: self.bias}
        return message

    def split_state(
        self, *, parameters: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        if self.config.reference == "paper":
            return parameters, {}
        return parameters, {
            key: value for key, value in parameters.items() if is_statistic(name=key)
        }

    def client_update(self, *, worker: Any, job: Job) -> Result:
        tensors = dict(job.downlink.tensors)
        received = tensors.pop(BIAS, None)
        warm_up = job.operation == WARM_UP
        client = self.Client(
            config=self.config,
            warm_up=warm_up,
            received=received,
            scales=job.state.extra.get("scales"),
            averages=job.state.extra.get("averages"),
        )
        result: Result = worker.update(
            job=replace(
                job,
                operation="fit" if warm_up else job.operation,
                downlink=replace(job.downlink, tensors=tensors),
            ),
            client=client,
        )
        if warm_up:
            # Only the bias, its scales and the model's own statistics outlive the warm-up.
            result.state = replace(result.state, optimizer_state={}, scheduler_state={})
        extra = {} if warm_up else dict(result.uplink.tensors)
        if client.averages is not None:
            extra[BIAS] = client.averages.sum(0).cpu()
        if client.coreset is not None:
            extra[CORESET] = client.coreset
        result.uplink = replace(result.uplink, tensors=extra)
        return result

    # Server side.

    def initial_client_state(
        self, *, global_params: dict[str, Tensor], client_id: int, experiment: Any
    ) -> Any:
        self.initial = global_params
        return super().initial_client_state(
            global_params=global_params, client_id=client_id, experiment=experiment
        )

    def prepare_round(self, *, query: Any) -> None:
        """Algorithm 1's warm-up, once: every client trains one epoch from the initial model and sends its bias."""
        if self.bias is not None or not self.config.use_bias:
            return
        answers = query(operation=WARM_UP, tensors=self.initial)
        counts = [answer.uplink.scalars["train_samples"] for answer in answers]
        self.bias = combined(
            values=[answer.uplink.tensors[BIAS] for answer in answers],
            weights=[count / sum(counts) for count in counts],
        )
        self.initial = {}

    def select_clients(
        self, *, client_ids: list[int], current_iteration: int, seed: int
    ) -> list[int]:
        self.population = len(client_ids)
        return super().select_clients(
            client_ids=client_ids, current_iteration=current_iteration, seed=seed
        )

    def aggregate(
        self, *, uplinks: list[Message], global_params: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        config = self.config
        code = config.reference == "code"
        models = [
            {key: message.tensors[key] for key in global_params} for message in uplinks
        ]
        names = [key for key in global_params if not is_statistic(name=key)]
        if code:
            # The code averages parameters only; statistics come from one upload.
            merged = dict(models[0])
            share = [1 / len(models)] * len(models)
            for key in names:
                merged[key] = combined(
                    values=[model[key] for model in models], weights=share
                )
        else:
            merged = super().aggregate(
                uplinks=[
                    replace(message, tensors=model)
                    for message, model in zip(uplinks, models, strict=True)
                ],
                global_params=global_params,
            )
        if config.use_correction:
            divisor = self.population if code else 1
            for key in names:
                moved = combined(
                    values=[model[key] - global_params[key] for model in models],
                    weights=[1 / divisor] * len(models),
                )
                # Eq. 6: s <- s - beta * drift, then the average minus s / beta.
                state = self.drift.get(key, torch.zeros_like(moved))
                self.drift[key] = state - config.correction * moved
                merged[key] = merged[key] - self.drift[key] / config.correction
        if config.use_coreset:
            tuned = self.tune(
                start=merged,
                coreset=torch.cat([message.tensors[CORESET] for message in uplinks]),
            )
            for key in names:
                merged[key] = (
                    config.fusion * merged[key] + (1 - config.fusion) * tuned[key]
                )
        if config.use_bias:
            self.bias = combined(
                values=[message.tensors[BIAS] for message in uplinks],
                weights=[1 / len(uplinks)] * len(uplinks),
            )
        self.current_iteration += 1
        return merged

    def tune(self, *, start: dict[str, Tensor], coreset: Tensor) -> dict[str, Tensor]:
        """Masked reconstruction of the uploaded synthetic windows, from the parameters `start`."""
        config, experiment = self.config, self.experiment
        runtime = experiment.runtime
        device = execution_device(
            policy=runtime.device, remote=False, num_gpus=runtime.num_gpus
        )
        seed = derive_seed(
            seed=runtime.seed,
            current_iteration=self.current_iteration,
            client_id=-1,
            operation="fedal-server",
        )
        length = experiment.model.patch_length
        task = MaskedPatches(
            config=MaskedPatches.Config(
                patch_length=length,
                stride=length,
                mask_ratio=config.server_mask_ratio,
                revin=False,
            )
        )
        generator = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            model = get(category="models", name=experiment.model.name)(
                config=experiment.model
            )
            model.load_state_dict(start)
            model.to(device).train()
            optimizer = torch.optim.SGD(
                model.parameters(),
                # positional: the torch.optim learning-rate argument
                config.server_learning_rate,
            )
            for _ in range(config.server_epochs):
                for batch in coreset.split(config.server_batch_size):
                    masked, target = task.prepare(
                        batch_x=batch.to(device),
                        batch_y=batch,
                        output_length=0,
                        generator=generator,
                    )
                    kept = target.isnan()
                    errors = model.imputation(batch_x=masked) - target.nan_to_num()
                    loss = errors[~kept].square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    if config.server_gradient_norm:
                        nn.utils.clip_grad_norm_(
                            model.parameters(), config.server_gradient_norm
                        )
                    optimizer.step()
        return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def is_statistic(*, name: str) -> bool:
    """Whether a state entry is a BatchNorm running statistic."""
    return name.rsplit(".", 1)[-1] in STATISTICS


def combined(*, values: list[Tensor], weights: list[float]) -> Tensor:
    """The weighted sum of equally shaped tensors."""
    return torch.stack(
        [value * weight for value, weight in zip(values, weights, strict=True)]
    ).sum(0)


def bias_shape(*, model: Any, reference: str) -> tuple[int, ...]:
    width = model.config.d_model
    return (model.patches, width) if reference == "code" else (width,)


def moving_decompose(*, tokens: Tensor, period: int) -> tuple[Tensor, Tensor]:
    """Trend and the rest of [batch, channels, N, D] over the N patches, as Autoformer splits a series."""
    seasonal, trend = decompose(features=tokens.flatten(0, 1), kernel=period)
    return trend.view_as(tokens), seasonal.view_as(tokens)


def phase_decompose(*, tokens: Tensor, period: int) -> tuple[Tensor, Tensor]:
    """The code's classical decomposition: both parts are zero in the first and last `period // 2` patches.
    The seasonal part is the mean of each phase of the detrended tokens, centred over the phases."""
    count, half = tokens.shape[2], period // 2
    trend, seasonal = torch.zeros_like(tokens), torch.zeros_like(tokens)
    if count <= 2 * half:
        return trend, seasonal
    inner = slice(half, count - half)
    # The window of patch n covers n - half to n + half - 1.
    trend[:, :, inner] = tokens.unfold(2, period, 1).mean(-1)[:, :, : count - 2 * half]
    rest = (tokens - trend)[:, :, inner]
    phase = torch.arange(half, count - half, device=tokens.device) % period
    hits = functional.one_hot(phase, period).to(tokens.dtype)
    means = torch.einsum("bcnd,np->bcpd", rest, hits)
    means = means / hits.sum(0).clamp(min=1)[:, None]
    seasonal[:, :, inner] = (means - means.mean(2, keepdim=True))[:, :, phase]
    return trend, seasonal


def sample(*, batches: Any, size: int) -> Tensor:
    """The first `size` unmasked training windows, one per channel, as [size, N P, 1]."""
    found, count = [], 0
    for batch_x, batch_y in batches:
        # The target holds the masked patches and the input the kept ones.
        whole = torch.where(batch_y.isnan(), batch_x, batch_y)
        found.append(whole.transpose(1, 2).flatten(0, 1).unsqueeze(-1))
        count += len(found[-1])
        if count >= size:
            break
    return torch.cat(found)[:size]


def distill(*, model: Any, real: Tensor, config: FeDaL.Config) -> Tensor:
    """`coreset_size` synthetic windows that act on the model as the `real` ones do."""
    parameters = [value for value in model.parameters() if value.requires_grad]

    def gradient(*, windows: Tensor, graph: bool) -> tuple[Tensor, ...]:
        return torch.autograd.grad(
            model.imputation(batch_x=windows).mean(), parameters, create_graph=graph
        )

    def gradient_loss(*, windows: Tensor) -> Tensor:
        # Eq. 7 sums over the real windows. That is this loss times their number, plus a constant,
        # and Adam ignores the factor.
        wanted = gradient(windows=real, graph=False)
        found = gradient(windows=windows, graph=True)
        return torch.stack(
            [(one - two).square().sum() for one, two in zip(wanted, found, strict=True)]
        ).sum()

    def latent_loss(*, windows: Tensor) -> Tensor:
        def mean(*, windows: Tensor) -> Tensor:
            return model.latent(patches=model.split(batch_x=windows)).mean((0, 1))

        return (mean(windows=windows) - mean(windows=real).detach()).square().sum()

    def output_loss(*, windows: Tensor) -> Tensor:
        return functional.mse_loss(
            model.imputation(batch_x=windows).mean(0),
            model.imputation(batch_x=real).mean(0).detach(),
        )

    def descend(*, windows: Tensor, loss: Any, rate: float) -> Tensor:
        windows = windows.detach().requires_grad_(True)
        # positional: the torch.optim learning-rate argument
        optimizer = torch.optim.Adam([windows], rate)
        for _ in range(config.coreset_steps):
            (windows.grad,) = torch.autograd.grad(loss(windows=windows), windows)
            optimizer.step()
        return windows.detach()

    # Only the plain attention kernel has the second derivative that gradient matching takes.
    with sdpa_kernel(SDPBackend.MATH):
        model.train()
        coreset = descend(
            windows=torch.randn(
                config.coreset_size, *real.shape[1:], device=real.device
            ),
            loss=gradient_loss,
            rate=config.coreset_learning_rate,
        )
        length = (
            model.config.patch_length if config.reference == "code" else real.shape[1]
        )
        coreset = perturb(
            windows=coreset.unflatten(1, (-1, length)), scale=config.noise_scale
        ).flatten(1, 2)
        model.eval()
        return descend(
            windows=coreset,
            loss={
                "latent": latent_loss,
                "gradient": gradient_loss,
                "output": output_loss,
            }[config.alignment],
            rate=config.alignment_learning_rate,
        )


def perturb(*, windows: Tensor, scale: float) -> Tensor:
    """Gaussian noise on the Fourier amplitudes over axis 2; the phases stay."""
    spectrum = torch.fft.fft(windows, dim=2)
    amplitude = spectrum.abs() + scale * torch.randn_like(spectrum.abs())
    phase = torch.exp(1j * spectrum.angle())
    return torch.fft.ifft(amplitude * phase, dim=2).real
