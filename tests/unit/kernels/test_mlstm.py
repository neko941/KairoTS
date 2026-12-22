from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

import kairots.kernels.mlstm as mlstm_dispatch
from kairots.kernels import HAS_TRITON
from kairots.kernels.mlstm import mlstm, mlstm_kernels_backend
from kairots.kernels.mlstm.reference import (
    chunkwise_mlstm,
    parallel_mlstm,
    recurrent_mlstm,
    recurrent_mlstm_step,
)
from kairots.layers.mLSTM import mLSTM
from kairots.models.xLSTM import xLSTM
from kairots.runtime.statistics import model_statistics


def _inputs(
    batch_size: int, heads: int, steps: int, head_width: int
) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(11)
    shape = (batch_size, heads, steps, head_width)
    return (
        torch.randn(shape, dtype=torch.float64),
        torch.randn(shape, dtype=torch.float64),
        torch.randn(shape, dtype=torch.float64),
        torch.randn(batch_size, heads, steps, dtype=torch.float64) * 0.5,
        torch.randn(batch_size, heads, steps, dtype=torch.float64) * 0.5,
    )


def test_mlstm_parallel_recurrent_and_chunkwise_agree() -> None:
    for batch_size, heads, steps, head_width, chunk_size in (
        (2, 3, 17, 8, 4),
        (1, 2, 64, 4, 8),
        (2, 1, 5, 16, 1),
        (1, 2, 0, 4, 4),
    ):
        queries, keys, values, input_gate, forget_gate = _inputs(
            batch_size, heads, steps, head_width
        )
        parallel = parallel_mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
        )
        recurrent = recurrent_mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
        )
        chunkwise = chunkwise_mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            chunk_size=chunk_size,
        )
        torch.testing.assert_close(parallel, recurrent, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(parallel, chunkwise, atol=1e-10, rtol=1e-10)


def test_mlstm_gate_shapes_and_recurrent_step_agree() -> None:
    queries, keys, values, input_gate, forget_gate = _inputs(2, 2, 9, 4)
    parallel = parallel_mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
    )
    column_parallel = parallel_mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate.unsqueeze(-1),
        forget_gate=forget_gate.unsqueeze(-1),
    )
    torch.testing.assert_close(parallel, column_parallel, atol=1e-10, rtol=1e-10)

    state = None
    outputs = []
    for step in range(queries.shape[2]):
        hidden, state = recurrent_mlstm_step(
            queries=queries[:, :, step],
            keys=keys[:, :, step],
            values=values[:, :, step],
            input_gate=input_gate[:, :, step].unsqueeze(-1),
            forget_gate=forget_gate[:, :, step].unsqueeze(-1),
            state=state,
        )
        outputs.append(hidden)
    stepped = torch.stack(outputs, dim=2)
    torch.testing.assert_close(parallel, stepped, atol=1e-10, rtol=1e-10)


def test_mlstm_gradients_agree_across_forms() -> None:
    queries, keys, values, input_gate, forget_gate = _inputs(2, 2, 13, 4)
    target = torch.randn_like(queries)
    base = (queries, keys, values, input_gate, forget_gate)
    parallel_inputs = [tensor.clone().requires_grad_(True) for tensor in base]
    recurrent_inputs = [tensor.clone().requires_grad_(True) for tensor in base]
    chunkwise_inputs = [tensor.clone().requires_grad_(True) for tensor in base]

    parallel = parallel_mlstm(
        queries=parallel_inputs[0],
        keys=parallel_inputs[1],
        values=parallel_inputs[2],
        input_gate=parallel_inputs[3],
        forget_gate=parallel_inputs[4],
    )
    recurrent = recurrent_mlstm(
        queries=recurrent_inputs[0],
        keys=recurrent_inputs[1],
        values=recurrent_inputs[2],
        input_gate=recurrent_inputs[3],
        forget_gate=recurrent_inputs[4],
    )
    chunkwise = chunkwise_mlstm(
        queries=chunkwise_inputs[0],
        keys=chunkwise_inputs[1],
        values=chunkwise_inputs[2],
        input_gate=chunkwise_inputs[3],
        forget_gate=chunkwise_inputs[4],
        chunk_size=5,
    )
    parallel_grads = torch.autograd.grad((parallel * target).sum(), parallel_inputs)
    recurrent_grads = torch.autograd.grad((recurrent * target).sum(), recurrent_inputs)
    chunkwise_grads = torch.autograd.grad((chunkwise * target).sum(), chunkwise_inputs)
    for reference, candidate in zip(parallel_grads, recurrent_grads, strict=True):
        torch.testing.assert_close(reference, candidate, atol=1e-10, rtol=1e-10)
    for reference, candidate in zip(parallel_grads, chunkwise_grads, strict=True):
        torch.testing.assert_close(reference, candidate, atol=1e-10, rtol=1e-10)


def test_mlstm_gradcheck_float64() -> None:
    queries, keys, values, input_gate, forget_gate = _inputs(1, 1, 3, 2)
    inputs = [
        tensor.requires_grad_(True)
        for tensor in (queries, keys, values, input_gate, forget_gate)
    ]
    assert torch.autograd.gradcheck(
        lambda q, k, v, i, f: parallel_mlstm(
            queries=q,
            keys=k,
            values=v,
            input_gate=i,
            forget_gate=f,
        ),
        inputs,
        eps=1e-6,
        atol=1e-5,
    )
    chunk_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (queries, keys, values, input_gate, forget_gate)
    ]
    assert torch.autograd.gradcheck(
        lambda q, k, v, i, f: chunkwise_mlstm(
            queries=q,
            keys=k,
            values=v,
            input_gate=i,
            forget_gate=f,
            chunk_size=2,
        ),
        chunk_inputs,
        eps=1e-6,
        atol=1e-5,
    )


def test_mlstm_cpu_dispatch_matches_reference() -> None:
    queries, keys, values, input_gate, forget_gate = _inputs(2, 2, 11, 4)
    auto_out = mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        backend="auto",
    )
    pytorch_out = mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        backend="pytorch",
    )
    torch.testing.assert_close(auto_out, pytorch_out, atol=1e-10, rtol=1e-10)


@pytest.mark.upstream
def test_mlstm_upstream_layer_parity() -> None:
    xlstm = pytest.importorskip("xlstm")
    torch.manual_seed(3)
    config = xlstm.mLSTMLayerConfig(
        embedding_dim=16,
        num_heads=2,
        conv1d_kernel_size=4,
        qkv_proj_blocksize=4,
        proj_factor=2.0,
        bias=False,
        dropout=0.0,
        context_length=9,
    )
    upstream = xlstm.mLSTMLayer(config=config).eval()
    ours = mLSTM(
        d_model=16,
        heads=2,
        conv1d_kernel_size=4,
        qkv_proj_blocksize=4,
        proj_factor=2.0,
        dropout=0.0,
        bias=False,
    ).eval()
    with torch.no_grad():
        ours.projection_up.weight.copy_(upstream.proj_up.weight)
        ours.projection_down.weight.copy_(upstream.proj_down.weight)
        ours.learnable_skip.copy_(upstream.learnable_skip)
        for ours_projection, upstream_projection in (
            (ours.q_proj, upstream.q_proj),
            (ours.k_proj, upstream.k_proj),
            (ours.v_proj, upstream.v_proj),
        ):
            ours_projection.weight.copy_(upstream_projection.weight)
        assert ours.convolution is not None
        assert ours.convolution.convolution is not None
        assert ours.convolution.convolution.bias is not None
        ours.convolution.convolution.weight.copy_(upstream.conv1d.conv.weight)
        ours.convolution.convolution.bias.copy_(upstream.conv1d.conv.bias)
        ours.cell.input_gate.weight.copy_(upstream.mlstm_cell.igate.weight)
        ours.cell.input_gate.bias.copy_(upstream.mlstm_cell.igate.bias)
        ours.cell.forget_gate.weight.copy_(upstream.mlstm_cell.fgate.weight)
        ours.cell.forget_gate.bias.copy_(upstream.mlstm_cell.fgate.bias)
        assert ours.cell.output_norm.weight is not None
        ours.cell.output_norm.weight.copy_(upstream.mlstm_cell.outnorm.weight)
    features = torch.randn(2, 9, 16)
    with torch.no_grad():
        actual = ours(features=features)
        expected = upstream(features)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def _small_mlstm_inputs() -> tuple[torch.Tensor, ...]:
    return _inputs(2, 2, 11, 4)


def test_mlstm_dispatch_rejects_unknown_backend() -> None:
    queries, keys, values, input_gate, forget_gate = _small_mlstm_inputs()
    with pytest.raises(ValueError, match="backend must be one of"):
        mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            backend="other",  # type: ignore[arg-type]
        )


def test_mlstm_library_backend_reports_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries, keys, values, input_gate, forget_gate = _small_mlstm_inputs()
    monkeypatch.setattr(mlstm_dispatch, "mlstm_kernels_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"kairots\[xlstm\]"):
        mlstm(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            backend="mlstm_kernels",
        )


def test_mlstm_library_backend_falls_back_to_native_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries, keys, values, input_gate, forget_gate = _small_mlstm_inputs()
    monkeypatch.setattr(mlstm_dispatch, "mlstm_kernels_available", lambda: True)
    expected = parallel_mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
    )
    actual = mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        backend="mlstm_kernels",
    )
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_mlstm_auto_dispatches_to_available_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries, keys, values, input_gate, forget_gate = _small_mlstm_inputs()
    calls: list[str] = []

    def fake_mlstm_kernels(
        *,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        input_gate: torch.Tensor,
        forget_gate: torch.Tensor,
        chunk_size: int,
        epsilon: float,
    ) -> torch.Tensor:
        calls.append("mlstm_kernels")
        return torch.zeros_like(queries)

    monkeypatch.setattr(mlstm_dispatch, "mlstm_kernels_available", lambda: True)
    monkeypatch.setattr(mlstm_dispatch, "can_use_mlstm_kernels", lambda **_: True)
    monkeypatch.setattr(mlstm_dispatch, "mlstm_kernels", fake_mlstm_kernels)
    actual = mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        backend="auto",
    )
    assert calls == ["mlstm_kernels"]
    assert actual.shape == queries.shape


def _cuda_mlstm_inputs(*, heads: int, head_width: int) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(43 + head_width)
    device = torch.device("cuda")
    batch_size, steps = 2, 32
    shape = (batch_size, heads, steps, head_width)
    queries = torch.randn(shape, device=device, dtype=torch.float32)
    keys = torch.randn(shape, device=device, dtype=torch.float32)
    values = torch.randn(shape, device=device, dtype=torch.float32)
    input_gate = (
        torch.randn(batch_size, heads, steps, device=device, dtype=torch.float32) * 0.5
    ).unsqueeze(-1)
    forget_gate = (
        torch.randn(batch_size, heads, steps, device=device, dtype=torch.float32) * 0.5
    ).unsqueeze(-1)
    return queries, keys, values, input_gate, forget_gate


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and HAS_TRITON
        and mlstm_kernels_backend.mlstm_kernels_available()
    ),
    reason="requires CUDA, Triton, and mlstm_kernels",
)
@pytest.mark.parametrize("head_width", [32, 16])
def test_mlstm_kernels_backend_parity_float32(head_width: int) -> None:
    """Compare operator outputs; upstream omits normalizer gradients that cancel after layer normalization."""
    queries, keys, values, input_gate, forget_gate = _cuda_mlstm_inputs(
        heads=2, head_width=head_width
    )
    chunk_size, epsilon = 32, 1e-6
    assert mlstm_kernels_backend.can_use_mlstm_kernels(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        chunk_size=chunk_size,
    )
    native_output = mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        backend="pytorch",
        chunk_size=chunk_size,
        epsilon=epsilon,
    )
    candidate_output = mlstm(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        backend="mlstm_kernels",
        chunk_size=chunk_size,
        epsilon=epsilon,
    )
    torch.testing.assert_close(candidate_output, native_output, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON), reason="requires CUDA and Triton"
)
def test_mlstm_kernels_refuses_fewer_steps_than_the_head_width() -> None:
    queries, keys, values, input_gate, forget_gate = _cuda_mlstm_inputs(
        heads=2, head_width=64
    )
    assert not mlstm_kernels_backend.can_use_mlstm_kernels(
        queries=queries,
        keys=keys,
        values=values,
        input_gate=input_gate,
        forget_gate=forget_gate,
        chunk_size=64,
    )


def _force_native_mlstm_model(*, model: xLSTM) -> None:
    for block in model.encoder:
        layer: Any = block.xlstm
        layer.backend = "pytorch"
        layer.cell.backend = "pytorch"


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and HAS_TRITON
        and mlstm_kernels_backend.mlstm_kernels_available()
    ),
    reason="requires CUDA, Triton, and mlstm_kernels",
)
def test_xlstm_model_mlstm_kernels_parity_and_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(23)
    device = torch.device("cuda")
    config = xLSTM.Config(
        input_length=32,
        output_length=8,
        input_channels=2,
        output_channels=2,
        d_model=32,
        d_ff=48,
        encoder_layers=1,
        heads=2,
        slstm_at=(),
        conv1d_kernel_size=4,
        qkv_proj_blocksize=4,
        proj_factor=2.0,
        dropout=0.0,
    )
    library_model = xLSTM(config=config).to(device)
    for block in library_model.encoder:
        layer: Any = block.xlstm
        layer.backend = "mlstm_kernels"
        layer.cell.backend = "mlstm_kernels"
    native_model = copy.deepcopy(library_model)
    _force_native_mlstm_model(model=native_model)
    batch_x = torch.randn(2, 32, 2, device=device)
    grad_target = torch.randn(2, 8, 2, device=device)
    calls: list[str] = []
    original = mlstm_dispatch.mlstm_kernels

    def counting_mlstm_kernels(
        *,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        input_gate: torch.Tensor,
        forget_gate: torch.Tensor,
        chunk_size: int,
        epsilon: float,
    ) -> torch.Tensor:
        calls.append("mlstm_kernels")
        return original(
            queries=queries,
            keys=keys,
            values=values,
            input_gate=input_gate,
            forget_gate=forget_gate,
            chunk_size=chunk_size,
            epsilon=epsilon,
        )

    monkeypatch.setattr(mlstm_dispatch, "mlstm_kernels", counting_mlstm_kernels)
    library_output = library_model(batch_x=batch_x)
    assert calls
    monkeypatch.setattr(mlstm_dispatch, "mlstm_kernels", original)
    native_output = native_model(batch_x=batch_x)
    torch.testing.assert_close(library_output, native_output, atol=1e-4, rtol=1e-4)
    (library_output * grad_target).sum().backward()
    (native_output * grad_target).sum().backward()
    for (_, library_param), (_, native_param) in zip(
        library_model.named_parameters(),
        native_model.named_parameters(),
        strict=True,
    ):
        assert library_param.grad is not None
        assert native_param.grad is not None
        torch.testing.assert_close(
            library_param.grad, native_param.grad, atol=1e-3, rtol=1e-3
        )
    auto_stats = model_statistics(model=library_model, batch_x=batch_x)
    native_stats = model_statistics(model=native_model, batch_x=batch_x)
    assert auto_stats["mult_adds"] > 0
    assert auto_stats["mult_adds"] == native_stats["mult_adds"]
