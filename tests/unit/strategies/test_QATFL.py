"""QAT-FL against Fang et al. (IEEE TMLCN 2026), doi:10.1109/TMLCN.2025.3635050: the uniform quantizer (Eqs. 7-10), its bit cost (Eq. 11), fake quantization with STE (Eqs. 12, 21), tau plain then M QAT epochs (Algorithm 1), the unweighted server rule (Eq. 22), the Lloyd-Max quantizer (Eqs. 15-17) and adaptive bits (Eqs. 28, 31)."""

import math
from functools import partial
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from kairots.runtime.contracts import ClientState, Job, Message, Result
from kairots.strategies.FakeQuantized import FakeQuantized, FakeQuantizedForward
from kairots.strategies.QATFL import BITS_KEY, QATFL, codec, lloyd_max, quantize
from kairots.strategies.RealQuantized import RealQuantized


def _params() -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "weight": torch.randn(3, 5, generator=generator),
        "bias": torch.randn(3, generator=generator),
    }


class _Worker:
    def __init__(self, *, delta: dict[str, Tensor], loss: float = 1.0) -> None:
        self.delta = delta
        self.loss = loss
        self.downlink: Message | None = None
        self.client: Any = None
        self.state: ClientState | None = None

    def update(self, *, job: Job, client: Any) -> Result:
        self.client, self.state, self.downlink = client, job.state, job.downlink
        tensors = {
            name: value + self.delta[name]
            for name, value in job.downlink.tensors.items()
        }
        return Result(
            operation_id=job.operation_id,
            uplink=Message(
                sender=job.downlink.receiver,
                receiver=job.downlink.sender,
                tensors=tensors,
            ),
            state=ClientState(version=1),
            metrics={"train_loss": self.loss},
            train_samples=8,
        )


def _job(*, strategy: QATFL, params: dict[str, Tensor], client_id: int) -> Job:
    return Job(
        operation_id=(0, client_id, "fit"),
        operation="fit",
        downlink=strategy.build_downlink(global_params=params, client_id=client_id),
        state=ClientState(optimizer_state={"step": 3}),
        seed=1000 + client_id,
        client_id=client_id,
    )


@pytest.mark.parametrize("bits", [1, 3, 8])
def test_quantizer_is_an_unbiased_affine_grid_of_2_to_the_bits_levels(
    bits: int,
) -> None:
    vector = torch.linspace(-0.7, 1.3, 50)
    scale = (vector.max() - vector.min()) / (2**bits - 1)
    zero = 2**bits - 1 - torch.round(vector.max() / scale)
    generator = torch.Generator().manual_seed(0)
    draws = torch.stack(
        [quantize(vector=vector, bits=bits, generator=generator) for _ in range(4000)]
    )
    levels = draws / scale + zero
    assert torch.allclose(levels, levels.round(), atol=1e-3)
    assert levels.round().min() >= 0 and levels.round().max() <= 2**bits - 1
    # Eq. 7 rounds up with probability equal to the fractional part: unbiased away from the clamped ends.
    inside = (vector / scale + zero >= 0) & (vector / scale + zero <= 2**bits - 1)
    assert torch.allclose(draws.mean(dim=0)[inside], vector[inside], atol=0.03 * scale)


def test_constant_vector_passes_unchanged() -> None:
    vector = torch.full((4,), 0.5)
    assert torch.equal(
        quantize(vector=vector, bits=2, generator=torch.Generator()), vector
    )


def test_fake_quantized_forward_uses_one_quantizer_and_identity_gradient() -> None:
    model = nn.Linear(4, 2)
    batch_x = torch.randn(6, 4)

    class Wrapped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = model

        def forward(self, *, batch_x: Tensor) -> Tensor:
            return self.linear(batch_x)

    wrapped = Wrapped()
    fake = FakeQuantizedForward(
        model=wrapped,
        codec=partial(codec, quantizer="uniform", bits=2),
        generator=torch.Generator().manual_seed(1),
    )
    output = fake(batch_x=batch_x)
    # The same draw on the whole flat vector: weight and bias share one scale.
    flat = torch.cat([model.weight.detach().reshape(-1), model.bias.detach()])
    expected = quantize(vector=flat, bits=2, generator=torch.Generator().manual_seed(1))
    weight, bias = expected[:8].view(2, 4), expected[8:]
    assert torch.allclose(output, batch_x @ weight.T + bias)
    # STE (Eq. 12): d loss / d w is the gradient at the quantized weights.
    output.sum().backward()
    assert model.weight.grad is not None and model.bias.grad is not None
    assert torch.allclose(model.weight.grad, batch_x.sum(dim=0).expand(2, 4))
    assert torch.allclose(model.bias.grad, torch.full((2,), 6.0))


def test_client_runs_tau_plain_epochs_then_m_qat_epochs() -> None:
    seen = []

    class Learner:
        def fit_epoch(self, *, model: Any, **_: Any) -> float:
            seen.append(type(model).__name__)
            return 0.0

    client = QATFL.Client(
        fake_epochs=2, codec=partial(codec, quantizer="uniform", bits=4)
    )
    client.fit(
        learner=Learner(),
        model=nn.Linear(1, 1),
        optimizer=None,
        batches=[],
        epochs=5,
        device=torch.device("cpu"),
        loss_function=None,
        reference_parameters={},
    )
    assert seen == ["Linear"] * 3 + ["FakeQuantizedForward"] * 2


def test_uplink_is_the_whole_quantized_update_billed_by_eq_11() -> None:
    params = _params()
    delta = {
        name: torch.linspace(-0.2, 0.3, value.numel()).view_as(value)
        for name, value in params.items()
    }
    strategy = QATFL(config=QATFL.Config(bits=3, qat_epochs=1))
    worker = _Worker(delta=delta)
    uplink = strategy.client_update(
        worker=worker, job=_job(strategy=strategy, params=params, client_id=0)
    ).uplink
    # Each round starts local training from w_k with a fresh optimizer.
    assert worker.state is not None and worker.state.optimizer_state == {}
    assert (worker.client.codec.keywords["bits"], worker.client.fake_epochs) == (3, 1)
    flat = torch.cat([delta[name].reshape(-1) for name in params])
    decoded = torch.cat([uplink.tensors[name].reshape(-1) for name in params])
    # One scale for the whole vector: at most 2**3 distinct values.
    assert len(decoded.unique()) <= 8
    assert (decoded - flat).abs().max() <= (flat.max() - flat.min()) / 7 + 1e-6
    d = flat.numel()
    assert uplink.encoded_bytes == math.ceil((d * 3 + d + 32) / 8)
    assert uplink.scalars == {}


def test_server_adds_the_unweighted_mean_update() -> None:
    params = _params()
    strategy = QATFL(config=QATFL.Config())
    uplinks = [
        strategy.client_update(
            worker=_Worker(
                delta={name: torch.full_like(v, shift) for name, v in params.items()}
            ),
            job=_job(strategy=strategy, params=params, client_id=client_id),
        ).uplink
        for client_id, shift in enumerate([0.1, -0.3])
    ]
    new = strategy.aggregate(uplinks=uplinks, global_params=params)
    for name, value in params.items():
        mean = (uplinks[0].tensors[name] + uplinks[1].tensors[name]) / 2
        assert torch.allclose(new[name], value + mean)


def test_config_bounds() -> None:
    with pytest.raises(ValueError, match="bits"):
        QATFL.Config(bits=0)
    with pytest.raises(ValueError, match="qat_epochs"):
        QATFL.Config(qat_epochs=-1)


def test_lloyd_max_levels_are_their_cells_means() -> None:
    vector = torch.tensor([0.0, 0.1, 0.2, 9.0, 10.0, 11.0])
    decoded = lloyd_max(vector=vector, bits=1)
    assert torch.allclose(decoded, torch.tensor([0.1, 0.1, 0.1, 10.0, 10.0, 10.0]))
    many = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    assert len(lloyd_max(vector=many, bits=3).unique()) <= 8


def test_lloyd_max_uplink_bills_indices_and_codebook() -> None:
    params = _params()
    delta = {
        name: torch.linspace(-0.2, 0.3, value.numel()).view_as(value)
        for name, value in params.items()
    }
    strategy = QATFL(config=QATFL.Config(bits=2, quantizer="lloyd_max"))
    uplink = strategy.client_update(
        worker=_Worker(delta=delta),
        job=_job(strategy=strategy, params=params, client_id=0),
    ).uplink
    decoded = torch.cat([uplink.tensors[name].reshape(-1) for name in params])
    assert len(decoded.unique()) <= 4
    d = decoded.numel()
    assert uplink.encoded_bytes == math.ceil((d * 2 + 32 * 4) / 8)


def test_adaptive_bits_follow_eqs_28_and_31() -> None:
    params = _params()
    delta = {
        name: torch.linspace(-1, 1, v.numel()).view_as(v) for name, v in params.items()
    }
    strategy = QATFL(config=QATFL.Config(bits=4, adaptive_bits=True))
    downlink = strategy.build_downlink(global_params=params, client_id=0)
    # The round's bit count costs one byte beside the full-precision model.
    assert int(downlink.tensors[BITS_KEY]) == 4
    assert downlink.billed_bytes == 4 * sum(v.numel() for v in params.values()) + 1

    def round_with(loss: float) -> int:
        worker = _Worker(delta=delta, loss=loss)
        job = _job(strategy=strategy, params=params, client_id=0)
        uplink = strategy.client_update(worker=worker, job=job).uplink
        # The worker never sees the bit count; the client trains and uploads with it.
        assert worker.downlink is not None and BITS_KEY not in worker.downlink.tensors
        assert worker.client.codec.keywords["bits"] == int(
            job.downlink.tensors[BITS_KEY]
        )
        assert uplink.scalars == {"train_loss": loss}
        strategy.aggregate(uplinks=[uplink], global_params=params)
        return strategy.round_bits

    # f(w_0) = 1: s_1 = s_0 = 16 levels, 4 bits.
    assert round_with(1.0) == 4
    # f(w_k) = 1/4: s = sqrt(4) * 16 = 32 levels, 5 bits.
    assert round_with(0.25) == 5
    assert round_with(1e-12) == 16


def test_options_default_off() -> None:
    config = QATFL.Config()
    assert (config.quantizer, config.adaptive_bits) == ("uniform", False)
    params = _params()
    downlink = QATFL(config=config).build_downlink(global_params=params, client_id=0)
    assert BITS_KEY not in downlink.tensors
    with pytest.raises(ValueError, match="quantizer"):
        QATFL.Config(quantizer="kmeans")


def test_qatfl_is_both_real_and_fake_quantized() -> None:
    assert issubclass(QATFL, RealQuantized) and issubclass(QATFL, FakeQuantized)
    client = QATFL(config=QATFL.Config(bits=3, qat_epochs=1)).client(
        job=cast(Job, type("J", (), {"seed": 0})())
    )
    assert isinstance(client, FakeQuantized.Client) and client.fake_epochs == 1
