from __future__ import annotations

import copy
import re
import subprocess
from importlib.util import find_spec
from typing import Any, Literal

import pytest
import torch

import kairots.kernels.slstm as slstm_dispatch
from kairots.kernels import HAS_TRITON, has_cuda_toolchain
from kairots.kernels.slstm import flashrnn_backend, slstm, xlstm_backend
from kairots.kernels.slstm.reference import slstm_reference
from kairots.layers.mLSTM import mLSTM
from kairots.layers.sLSTM import sLSTM
from kairots.models.xLSTM import xLSTM
from kairots.runtime.statistics import model_statistics


def _hand_slstm(
    *,
    gates: torch.Tensor,
    recurrent_kernel: torch.Tensor,
    bias: torch.Tensor,
    forget_gate_clip: float | None = None,
) -> torch.Tensor:
    batch_size, steps, gate_width = gates.shape
    heads, head_width, kernel_width = recurrent_kernel.shape
    hidden = heads * head_width
    assert gate_width == 4 * hidden
    assert kernel_width == 4 * head_width
    internal_kernel = recurrent_kernel.reshape(
        heads, head_width, 4, head_width
    ).permute(0, 2, 3, 1)
    cell_state = torch.zeros(batch_size, heads, head_width, dtype=gates.dtype)
    normalizer_state = torch.zeros_like(cell_state)
    max_state = torch.zeros_like(cell_state)
    hidden_state = torch.zeros_like(cell_state)
    outputs = []
    for step in range(steps):
        preactivation = (
            gates[:, step].reshape(batch_size, 4, heads, head_width).permute(0, 2, 1, 3)
        )
        recurrent = torch.einsum("bhi,hgoi->bhgo", hidden_state, internal_kernel)
        raw = preactivation + recurrent + bias.unsqueeze(0)
        input_raw, forget_raw, cell_raw, output_raw = raw.unbind(dim=2)
        if forget_gate_clip is not None:
            forget_raw = forget_raw.clamp(max=forget_gate_clip)
        log_forget_plus_max = max_state + torch.nn.functional.logsigmoid(forget_raw)
        max_new = torch.where(
            normalizer_state == 0,
            input_raw,
            torch.maximum(input_raw, log_forget_plus_max),
        )
        input_gate = torch.minimum(
            torch.exp(input_raw - max_new), torch.ones_like(input_raw)
        )
        forget_gate = torch.minimum(
            torch.exp(log_forget_plus_max - max_new),
            torch.ones_like(input_raw),
        )
        output_gate = torch.sigmoid(output_raw)
        cell_state = forget_gate * cell_state + input_gate * torch.tanh(cell_raw)
        normalizer_state = forget_gate * normalizer_state + input_gate
        hidden_state = output_gate * cell_state / normalizer_state
        max_state = max_new
        outputs.append(hidden_state)
    return torch.stack(outputs, dim=2)


def test_slstm_matches_hand_written_equations() -> None:
    torch.manual_seed(7)
    batch_size, steps, heads, head_width = 2, 11, 3, 4
    gates = torch.randn(batch_size, steps, 4 * heads * head_width, dtype=torch.float64)
    recurrent_kernel = (
        torch.randn(heads, head_width, 4 * head_width, dtype=torch.float64) * 0.1
    )
    bias = torch.randn(heads, 4, head_width, dtype=torch.float64) * 0.1
    actual = slstm_reference(gates=gates, recurrent_kernel=recurrent_kernel, bias=bias)
    expected = _hand_slstm(gates=gates, recurrent_kernel=recurrent_kernel, bias=bias)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_slstm_forget_gate_clip_matches_hand_written_equations() -> None:
    torch.manual_seed(13)
    batch_size, steps, heads, head_width = 2, 6, 2, 3
    gates = (
        torch.randn(batch_size, steps, 4 * heads * head_width, dtype=torch.float64)
        * 2.0
    )
    recurrent_kernel = (
        torch.randn(heads, head_width, 4 * head_width, dtype=torch.float64) * 0.2
    )
    bias = torch.randn(heads, 4, head_width, dtype=torch.float64) * 0.3
    clipped = slstm_reference(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        forget_gate_clip=0.5,
    )
    expected = _hand_slstm(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        forget_gate_clip=0.5,
    )
    unclipped = slstm_reference(
        gates=gates, recurrent_kernel=recurrent_kernel, bias=bias
    )
    torch.testing.assert_close(clipped, expected, atol=1e-10, rtol=1e-10)
    assert not torch.allclose(clipped, unclipped)


def test_slstm_stabilizer_stays_finite_for_large_preactivations() -> None:
    batch_size, steps, heads, head_width = 1, 4, 1, 2
    gates = torch.zeros(batch_size, steps, 4 * heads * head_width, dtype=torch.float64)
    gates[:, :, : heads * head_width] = 80.0
    gates[:, :, heads * head_width : 2 * heads * head_width] = 80.0
    recurrent_kernel = torch.zeros(
        heads, head_width, 4 * head_width, dtype=torch.float64
    )
    bias = torch.zeros(heads, 4, head_width, dtype=torch.float64)
    output = slstm_reference(gates=gates, recurrent_kernel=recurrent_kernel, bias=bias)
    assert torch.isfinite(output).all()


def test_slstm_gradcheck_float64() -> None:
    torch.manual_seed(17)
    gates = torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True)
    recurrent_kernel = (
        torch.randn(1, 2, 8, dtype=torch.float64, requires_grad=True) * 0.2
    )
    bias = torch.randn(1, 4, 2, dtype=torch.float64, requires_grad=True) * 0.2
    assert torch.autograd.gradcheck(
        lambda g, r, b: slstm_reference(gates=g, recurrent_kernel=r, bias=b),
        (gates, recurrent_kernel, bias),
        eps=1e-6,
        atol=1e-5,
    )


def test_slstm_cpu_dispatch_matches_reference() -> None:
    torch.manual_seed(19)
    gates = torch.randn(2, 7, 32, dtype=torch.float64)
    recurrent_kernel = torch.randn(2, 4, 16, dtype=torch.float64) * 0.1
    bias = torch.randn(2, 4, 4, dtype=torch.float64) * 0.1
    auto_out = slstm(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        backend="auto",
    )
    pytorch_out = slstm(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        backend="pytorch",
    )
    torch.testing.assert_close(auto_out, pytorch_out, atol=1e-10, rtol=1e-10)


@pytest.mark.upstream
@pytest.mark.parametrize("conv1d_kernel_size", [4, 0])
def test_slstm_upstream_layer_parity(conv1d_kernel_size: int) -> None:
    xlstm = pytest.importorskip("xlstm")
    torch.manual_seed(23)
    config = xlstm.sLSTMLayerConfig(
        embedding_dim=16,
        num_heads=2,
        conv1d_kernel_size=conv1d_kernel_size,
        group_norm_weight=True,
        dropout=0.0,
        backend="vanilla",
        dtype="float32",
        batch_size=2,
    )
    upstream = xlstm.sLSTMLayer(config=config).eval()
    ours = sLSTM(
        d_model=16,
        heads=2,
        conv1d_kernel_size=conv1d_kernel_size,
        dropout=0.0,
        group_norm_weight=True,
    ).eval()
    with torch.no_grad():
        ours.input_gate.weight.copy_(upstream.fgate.weight)
        ours.forget_gate.weight.copy_(upstream.igate.weight)
        ours.cell_gate.weight.copy_(upstream.zgate.weight)
        ours.output_gate.weight.copy_(upstream.ogate.weight)
        cell = upstream.slstm_cell
        external_kernel = cell._recurrent_kernel_int2ext(cell._recurrent_kernel_)
        ours.recurrent_kernel.copy_(external_kernel.reshape(2, 8, 32))
        ours.bias.copy_(cell._bias_int2ext(cell._bias_))
        assert ours.group_norm.weight is not None
        ours.group_norm.weight.copy_(upstream.group_norm.weight)
        if ours.convolution is not None:
            assert ours.convolution.convolution is not None
            assert ours.convolution.convolution.bias is not None
            ours.convolution.convolution.weight.copy_(upstream.conv1d.conv.weight)
            ours.convolution.convolution.bias.copy_(upstream.conv1d.conv.bias)
    features = torch.randn(2, 9, 16)
    with torch.no_grad():
        actual = ours(features=features)
        expected = upstream(features)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def _small_slstm_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(37)
    gates = torch.randn(2, 5, 4 * 2 * 4, dtype=torch.float64)
    recurrent_kernel = torch.randn(2, 4, 4 * 4, dtype=torch.float64) * 0.1
    bias = torch.randn(2, 4, 4, dtype=torch.float64) * 0.1
    return gates, recurrent_kernel, bias


def test_slstm_dispatch_rejects_unknown_backend() -> None:
    gates, recurrent_kernel, bias = _small_slstm_inputs()
    with pytest.raises(ValueError, match="backend must be one of"):
        slstm(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            backend="other",  # type: ignore[arg-type]
        )


def test_slstm_library_backends_report_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gates, recurrent_kernel, bias = _small_slstm_inputs()
    monkeypatch.setattr(slstm_dispatch, "flashrnn_available", lambda: False)
    monkeypatch.setattr(slstm_dispatch, "xlstm_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"kairots\[xlstm\]"):
        slstm(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            backend="flashrnn",
        )
    with pytest.raises(RuntimeError, match=r"kairots\[xlstm\]"):
        slstm(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            backend="xlstm_cuda",
        )


@pytest.mark.parametrize("backend", ["flashrnn", "xlstm_cuda"])
def test_slstm_library_backends_fall_back_to_native_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["flashrnn", "xlstm_cuda"],
) -> None:
    gates, recurrent_kernel, bias = _small_slstm_inputs()
    monkeypatch.setattr(slstm_dispatch, "flashrnn_available", lambda: True)
    monkeypatch.setattr(slstm_dispatch, "xlstm_available", lambda: True)
    expected = slstm_reference(
        gates=gates, recurrent_kernel=recurrent_kernel, bias=bias
    )
    actual = slstm(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        backend=backend,
    )
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_slstm_auto_dispatches_to_available_flashrnn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gates, recurrent_kernel, bias = _small_slstm_inputs()
    calls: list[str] = []

    def fake_flashrnn_slstm(
        *, gates: torch.Tensor, recurrent_kernel: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        calls.append("flashrnn")
        batch_size, steps, _ = gates.shape
        heads, head_width, _ = recurrent_kernel.shape
        return torch.zeros(batch_size, heads, steps, head_width, dtype=gates.dtype)

    monkeypatch.setattr(slstm_dispatch, "flashrnn_available", lambda: True)
    monkeypatch.setattr(slstm_dispatch, "can_use_flashrnn", lambda **_: True)
    monkeypatch.setattr(slstm_dispatch, "flashrnn_slstm", fake_flashrnn_slstm)
    actual = slstm(
        gates=gates,
        recurrent_kernel=recurrent_kernel,
        bias=bias,
        backend="auto",
    )
    assert calls == ["flashrnn"]
    assert actual.shape == (2, 2, 5, 4)


def _slstm_parity_inputs(
    *, heads: int, head_width: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(31 + head_width)
    device = torch.device("cuda")
    batch_size, steps = 2, 9
    gates = (
        torch.randn(
            batch_size,
            steps,
            4 * heads * head_width,
            device=device,
            dtype=dtype,
        )
        * 0.5
    )
    recurrent_kernel = (
        torch.randn(
            heads,
            head_width,
            4 * head_width,
            device=device,
            dtype=dtype,
        )
        * 0.05
    )
    bias = torch.zeros(heads, 4, head_width, device=device, dtype=dtype)
    bias[:, 1] = torch.linspace(3.0, 6.0, head_width, device=device, dtype=dtype)
    return gates, recurrent_kernel, bias


def _check_slstm_backend_parity(
    *,
    backend: Literal["flashrnn", "xlstm_cuda"],
    head_width: int,
    dtype: torch.dtype,
    forward_atol: float,
    forward_rtol: float,
    grad_atol: float,
    grad_rtol: float,
) -> None:
    gates, recurrent_kernel, bias = _slstm_parity_inputs(
        heads=2, head_width=head_width, dtype=dtype
    )
    if backend == "flashrnn":
        assert flashrnn_backend.can_use_flashrnn(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=None,
        )
    else:
        assert xlstm_backend.can_use_xlstm_cuda(
            gates=gates,
            recurrent_kernel=recurrent_kernel,
            bias=bias,
            forget_gate_clip=None,
        )
    native_tensors = [
        tensor.detach().to(torch.float32).clone().requires_grad_(True)
        for tensor in (gates, recurrent_kernel, bias)
    ]
    candidate_tensors = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (gates, recurrent_kernel, bias)
    ]
    native_output = slstm(
        gates=native_tensors[0],
        recurrent_kernel=native_tensors[1],
        bias=native_tensors[2],
        backend="pytorch",
    )
    candidate_output = slstm(
        gates=candidate_tensors[0],
        recurrent_kernel=candidate_tensors[1],
        bias=candidate_tensors[2],
        backend=backend,
    )
    torch.testing.assert_close(
        candidate_output.float(),
        native_output,
        atol=forward_atol,
        rtol=forward_rtol,
    )
    target = torch.randn_like(native_output)
    (native_output * target).sum().backward()
    (candidate_output * target.to(dtype)).sum().backward()
    for candidate_tensor, native_tensor in zip(
        candidate_tensors, native_tensors, strict=True
    ):
        assert candidate_tensor.grad is not None
        assert native_tensor.grad is not None
        torch.testing.assert_close(
            candidate_tensor.grad.float(),
            native_tensor.grad,
            atol=grad_atol,
            rtol=grad_rtol,
        )


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and HAS_TRITON
        and flashrnn_backend.flashrnn_available()
    ),
    reason="requires CUDA, Triton, and flashrnn",
)
@pytest.mark.parametrize("head_width", [32, 16])
def test_slstm_flashrnn_backend_parity_float32(head_width: int) -> None:
    _check_slstm_backend_parity(
        backend="flashrnn",
        head_width=head_width,
        dtype=torch.float32,
        forward_atol=1e-4,
        forward_rtol=1e-4,
        grad_atol=1e-3,
        grad_rtol=1e-3,
    )


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and HAS_TRITON
        and flashrnn_backend.flashrnn_available()
    ),
    reason="requires CUDA, Triton, and flashrnn",
)
@pytest.mark.parametrize("head_width", [64, 32])
def test_slstm_flashrnn_backend_parity_bfloat16(head_width: int) -> None:
    _check_slstm_backend_parity(
        backend="flashrnn",
        head_width=head_width,
        dtype=torch.bfloat16,
        forward_atol=5e-2,
        forward_rtol=5e-2,
        grad_atol=2e-1,
        grad_rtol=5e-2,
    )


def _xlstm_cuda_runtime_ready() -> bool:
    if not (
        torch.cuda.is_available()
        and xlstm_backend.xlstm_available()
        and has_cuda_toolchain()
    ):
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 8:
        return False
    if find_spec("xlstm._slstm") is not None:
        return True
    try:
        driver_text = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        nvcc_text = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except OSError, subprocess.SubprocessError:
        return True
    driver_match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", driver_text)
    nvcc_match = re.search(r"release (\d+)\.(\d+)", nvcc_text)
    if driver_match is None or nvcc_match is None:
        return True
    driver_version = tuple(int(part) for part in driver_match.groups())
    nvcc_version = tuple(int(part) for part in nvcc_match.groups())
    return driver_version >= nvcc_version


@pytest.mark.skipif(
    not _xlstm_cuda_runtime_ready(),
    reason="requires CUDA, xlstm, and a compatible CUDA toolchain",
)
@pytest.mark.parametrize("head_width", [32, 16])
def test_slstm_xlstm_cuda_backend_parity_bfloat16(head_width: int) -> None:
    _check_slstm_backend_parity(
        backend="xlstm_cuda",
        head_width=head_width,
        dtype=torch.bfloat16,
        forward_atol=5e-2,
        forward_rtol=5e-2,
        grad_atol=2e-1,
        grad_rtol=5e-2,
    )


@pytest.mark.upstream
def test_xlstm_cuda_parameter_mapping_matches_upstream() -> None:
    cell_module = pytest.importorskip("xlstm.blocks.slstm.cell")
    torch.manual_seed(41)
    config = cell_module.sLSTMCellConfig(
        16,
        2,
        backend="cuda",
        dtype="float32",
        dtype_b="float32",
        batch_size=2,
        enable_automatic_mixed_precision=True,
    )
    cell = cell_module.sLSTMCell_cuda(config, skip_backend_init=True)
    recurrent_kernel = torch.randn(2, 8, 4 * 8, dtype=torch.bfloat16)
    bias = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    prepared_kernel, prepared_bias = xlstm_backend.prepare_xlstm_cuda_parameters(
        recurrent_kernel=recurrent_kernel, bias=bias
    )
    torch.testing.assert_close(
        prepared_kernel,
        cell._recurrent_kernel_ext2int(recurrent_kernel),
    )
    assert prepared_bias.dtype == torch.float32
    torch.testing.assert_close(
        prepared_bias,
        cell._bias_ext2int(bias).float(),
    )


def _force_native_xlstm(*, model: xLSTM) -> None:
    for block in model.encoder:
        layer: Any = block.xlstm
        layer.backend = "pytorch"
        if isinstance(layer, mLSTM):
            layer.cell.backend = "pytorch"


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and HAS_TRITON
        and flashrnn_backend.flashrnn_available()
    ),
    reason="requires CUDA, Triton, and flashrnn",
)
def test_xlstm_model_flashrnn_parity_and_statistics(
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
        encoder_layers=2,
        heads=2,
        slstm_at=(0,),
        conv1d_kernel_size=4,
        qkv_proj_blocksize=4,
        proj_factor=2.0,
        dropout=0.0,
    )
    flashrnn_model = xLSTM(config=config).to(device)
    for block in flashrnn_model.encoder:
        layer: Any = block.xlstm
        if isinstance(layer, sLSTM):
            layer.backend = "flashrnn"
        else:
            layer.backend = "pytorch"
            layer.cell.backend = "pytorch"
    native_model = copy.deepcopy(flashrnn_model)
    _force_native_xlstm(model=native_model)
    batch_x = torch.randn(2, 32, 2, device=device)
    grad_target = torch.randn(2, 8, 2, device=device)
    calls: list[str] = []
    original = slstm_dispatch.flashrnn_slstm

    def counting_flashrnn(
        *, gates: torch.Tensor, recurrent_kernel: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        calls.append("flashrnn")
        return original(gates=gates, recurrent_kernel=recurrent_kernel, bias=bias)

    monkeypatch.setattr(slstm_dispatch, "flashrnn_slstm", counting_flashrnn)
    flashrnn_output = flashrnn_model(batch_x=batch_x)
    assert calls
    monkeypatch.setattr(slstm_dispatch, "flashrnn_slstm", original)
    native_output = native_model(batch_x=batch_x)
    torch.testing.assert_close(flashrnn_output, native_output, atol=1e-4, rtol=1e-4)
    (flashrnn_output * grad_target).sum().backward()
    (native_output * grad_target).sum().backward()
    for (_, flashrnn_param), (_, native_param) in zip(
        flashrnn_model.named_parameters(),
        native_model.named_parameters(),
        strict=True,
    ):
        assert flashrnn_param.grad is not None
        assert native_param.grad is not None
        torch.testing.assert_close(
            flashrnn_param.grad, native_param.grad, atol=1e-3, rtol=1e-3
        )
    auto_stats = model_statistics(model=flashrnn_model, batch_x=batch_x)
    native_stats = model_statistics(model=native_model, batch_x=batch_x)
    assert auto_stats["mult_adds"] > 0
    assert auto_stats["mult_adds"] == native_stats["mult_adds"]


@pytest.mark.skipif(
    not _xlstm_cuda_runtime_ready(),
    reason="requires CUDA, xlstm, and a compatible CUDA toolchain",
)
def test_xlstm_model_xlstm_cuda_parity_and_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(29)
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
        slstm_at=(0,),
        conv1d_kernel_size=4,
        qkv_proj_blocksize=4,
        proj_factor=2.0,
        dropout=0.0,
    )
    cuda_model = xLSTM(config=config).to(device=device, dtype=torch.bfloat16)
    for block in cuda_model.encoder:
        layer = block.xlstm
        assert isinstance(layer, sLSTM)
        layer.backend = "xlstm_cuda"
    native_model = copy.deepcopy(cuda_model).float()
    _force_native_xlstm(model=native_model)
    batch_native = torch.randn(2, 32, 2, device=device)
    batch_cuda = batch_native.to(torch.bfloat16)
    grad_target = torch.randn(2, 8, 2, device=device)
    calls: list[str] = []
    original = slstm_dispatch.xlstm_cuda_slstm

    def counting_xlstm(
        *, gates: torch.Tensor, recurrent_kernel: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        calls.append("xlstm_cuda")
        return original(gates=gates, recurrent_kernel=recurrent_kernel, bias=bias)

    monkeypatch.setattr(slstm_dispatch, "xlstm_cuda_slstm", counting_xlstm)
    cuda_output = cuda_model(batch_x=batch_cuda)
    assert calls
    monkeypatch.setattr(slstm_dispatch, "xlstm_cuda_slstm", original)
    native_output = native_model(batch_x=batch_native)
    torch.testing.assert_close(cuda_output.float(), native_output, atol=5e-2, rtol=5e-2)
    (cuda_output * grad_target.to(torch.bfloat16)).sum().backward()
    (native_output * grad_target).sum().backward()
    for (_, cuda_param), (_, native_param) in zip(
        cuda_model.named_parameters(),
        native_model.named_parameters(),
        strict=True,
    ):
        assert cuda_param.grad is not None
        assert native_param.grad is not None
        torch.testing.assert_close(
            cuda_param.grad.float(),
            native_param.grad,
            atol=2e-1,
            rtol=5e-2,
        )
    auto_stats = model_statistics(model=cuda_model, batch_x=batch_cuda)
    native_stats = model_statistics(model=native_model, batch_x=batch_native)
    assert auto_stats["mult_adds"] > 0
    assert auto_stats["mult_adds"] == native_stats["mult_adds"]
