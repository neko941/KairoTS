from __future__ import annotations

import copy
from typing import Any, Literal

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from kairots.kernels import HAS_TRITON, dispatch_mode_active, has_cuda_toolchain
from kairots.kernels.wkv5 import wkv5
from kairots.models.RWKVTS import RWKVTS
from kairots.runtime.statistics import model_statistics


def test_wkv5_cpu_fallback_and_validation() -> None:
    torch.manual_seed(0)
    receptance = torch.randn(2, 2, 16, 8)
    key = torch.randn(2, 2, 16, 8)
    value = torch.randn(2, 2, 16, 8)
    time_decay = torch.full((2, 1), -3.0)
    time_first = torch.full((2, 1), 0.25)

    auto_out = wkv5(
        receptance=receptance,
        key=key,
        value=value,
        time_decay=time_decay,
        time_first=time_first,
        reference="code",
        backend="auto",
    )
    pytorch_out = wkv5(
        receptance=receptance,
        key=key,
        value=value,
        time_decay=time_decay,
        time_first=time_first,
        reference="code",
        backend="pytorch",
    )
    torch.testing.assert_close(auto_out, pytorch_out)

    with pytest.raises(RuntimeError, match="CUDA"):
        wkv5(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
            backend="triton",
        )

    with pytest.raises(RuntimeError, match="CUDA"):
        wkv5(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
            backend="cuda",
        )

    with pytest.raises(ValueError, match="backend"):
        wkv5(
            receptance=receptance,
            key=key,
            value=value,
            time_decay=time_decay,
            time_first=time_first,
            backend="other",  # type: ignore[arg-type]
        )


def test_wkv5_dispatch_mode_and_flop_counter_cpu() -> None:
    assert not dispatch_mode_active()
    with FlopCounterMode(display=False):
        assert dispatch_mode_active()

    model = RWKVTS(
        config=RWKVTS.Config(
            input_length=32,
            output_length=8,
            input_channels=2,
            d_model=16,
            heads=2,
            encoder_layers=2,
            patch_length=8,
            stride=4,
        )
    )
    stats = model_statistics(model=model, batch_x=torch.randn(1, 32, 2))
    assert stats["mult_adds"] > 0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="requires CUDA and Triton",
)
@pytest.mark.parametrize("reference", ["code", "paper"])
@pytest.mark.parametrize(
    ("batch_size", "heads", "steps", "head_width"),
    [(2, 2, 1, 8), (2, 2, 42, 64), (2, 2, 128, 64), (2, 2, 25, 96)],
)
def test_wkv5_triton_matches_pytorch_forward_and_backward(
    reference: Literal["code", "paper"],
    batch_size: int,
    heads: int,
    steps: int,
    head_width: int,
) -> None:
    torch.manual_seed(17)
    device = torch.device("cuda")
    receptance = torch.randn(batch_size, heads, steps, head_width, device=device)
    key = torch.randn(batch_size, heads, steps, head_width, device=device)
    value = torch.randn(batch_size, heads, steps, head_width, device=device)
    param_cols = 1 if reference == "code" else head_width
    time_decay = torch.randn(heads, param_cols, device=device) - 2.0
    time_first = torch.randn(heads, param_cols, device=device) * 0.5
    grad_target = torch.randn(batch_size, heads, steps, head_width, device=device)

    ref_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (receptance, key, value, time_decay, time_first)
    ]
    tri_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (receptance, key, value, time_decay, time_first)
    ]

    ref_out = wkv5(
        receptance=ref_inputs[0],
        key=ref_inputs[1],
        value=ref_inputs[2],
        time_decay=ref_inputs[3],
        time_first=ref_inputs[4],
        reference=reference,
        backend="pytorch",
    )
    tri_out = wkv5(
        receptance=tri_inputs[0],
        key=tri_inputs[1],
        value=tri_inputs[2],
        time_decay=tri_inputs[3],
        time_first=tri_inputs[4],
        reference=reference,
        backend="triton",
    )
    torch.testing.assert_close(tri_out, ref_out, atol=1e-4, rtol=1e-4)

    (ref_out * grad_target).sum().backward()
    (tri_out * grad_target).sum().backward()
    for index, (tri_tensor, ref_tensor) in enumerate(
        zip(tri_inputs, ref_inputs, strict=True)
    ):
        assert tri_tensor.grad is not None, index
        if ref_tensor.grad is None:
            torch.testing.assert_close(
                tri_tensor.grad, torch.zeros_like(tri_tensor.grad)
            )
        else:
            torch.testing.assert_close(
                tri_tensor.grad, ref_tensor.grad, atol=1e-3, rtol=1e-3
            )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="requires CUDA and Triton",
)
@pytest.mark.parametrize("reference", ["code", "paper"])
def test_rwkvts_model_cuda_triton_parity_and_statistics(
    monkeypatch: pytest.MonkeyPatch, reference: Literal["code", "paper"]
) -> None:
    torch.manual_seed(23)
    device = torch.device("cuda")
    config = RWKVTS.Config(
        input_length=32,
        output_length=8,
        input_channels=2,
        d_model=32,
        heads=2,
        encoder_layers=2,
        patch_length=8,
        stride=4,
        dropout=0.0,
        reference=reference,
    )
    triton_model = RWKVTS(config=config).to(device)
    pytorch_model = copy.deepcopy(triton_model)
    batch_x = torch.randn(2, 32, 2, device=device)
    grad_target = torch.randn(2, 8, 2, device=device)

    tri_out = triton_model(batch_x=batch_x)

    import kairots.kernels.wkv5 as wkv5_mod

    monkeypatch.setattr(wkv5_mod, "should_use_triton", lambda **_: False)
    ref_out = pytorch_model(batch_x=batch_x)
    torch.testing.assert_close(tri_out, ref_out, atol=1e-4, rtol=1e-4)

    (tri_out * grad_target).sum().backward()
    (ref_out * grad_target).sum().backward()
    for (_, tri_param), (_, ref_param) in zip(
        triton_model.named_parameters(),
        pytorch_model.named_parameters(),
        strict=True,
    ):
        assert tri_param.grad is not None and ref_param.grad is not None
        torch.testing.assert_close(tri_param.grad, ref_param.grad, atol=1e-3, rtol=1e-3)

    monkeypatch.undo()
    auto_stats: dict[str, Any] = model_statistics(model=triton_model, batch_x=batch_x)
    monkeypatch.setattr(wkv5_mod, "should_use_triton", lambda **_: False)
    pytorch_stats: dict[str, Any] = model_statistics(
        model=triton_model, batch_x=batch_x
    )
    assert auto_stats["mult_adds"] > 0
    assert auto_stats["mult_adds"] == pytorch_stats["mult_adds"]


@pytest.mark.skipif(
    not (torch.cuda.is_available() and has_cuda_toolchain()),
    reason="requires CUDA and nvcc/ninja toolchain",
)
@pytest.mark.parametrize("reference", ["code", "paper"])
def test_wkv5_verbatim_cuda_kernel_matches_pytorch_bfloat16(
    reference: Literal["code", "paper"],
) -> None:
    torch.manual_seed(29)
    device = torch.device("cuda")
    batch_size, heads, steps, head_width = 2, 2, 42, 64
    receptance = torch.randn(
        batch_size, heads, steps, head_width, device=device, dtype=torch.bfloat16
    )
    key = torch.randn(
        batch_size, heads, steps, head_width, device=device, dtype=torch.bfloat16
    )
    value = torch.randn(
        batch_size, heads, steps, head_width, device=device, dtype=torch.bfloat16
    )
    param_cols = 1 if reference == "code" else head_width
    time_decay = torch.randn(heads, param_cols, device=device) - 2.0
    time_first = (
        torch.randn(heads, param_cols, device=device, dtype=torch.bfloat16) * 0.5
    )
    grad_target = torch.randn(
        batch_size, heads, steps, head_width, device=device, dtype=torch.bfloat16
    )

    ref_inputs = [
        tensor.float().detach().clone().requires_grad_(True)
        for tensor in (receptance, key, value, time_decay, time_first)
    ]
    cuda_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (receptance, key, value, time_decay, time_first)
    ]

    ref_out = wkv5(
        receptance=ref_inputs[0],
        key=ref_inputs[1],
        value=ref_inputs[2],
        time_decay=ref_inputs[3],
        time_first=ref_inputs[4],
        reference=reference,
        backend="pytorch",
    )
    cuda_out = wkv5(
        receptance=cuda_inputs[0],
        key=cuda_inputs[1],
        value=cuda_inputs[2],
        time_decay=cuda_inputs[3],
        time_first=cuda_inputs[4],
        reference=reference,
        backend="cuda",
    )
    torch.testing.assert_close(cuda_out.float(), ref_out, atol=5e-2, rtol=5e-2)

    (ref_out * grad_target.float()).sum().backward()
    (cuda_out * grad_target).sum().backward()
    for index, (cuda_tensor, ref_tensor) in enumerate(
        zip(cuda_inputs, ref_inputs, strict=True)
    ):
        assert cuda_tensor.grad is not None and ref_tensor.grad is not None, index
        torch.testing.assert_close(
            cuda_tensor.grad.float(), ref_tensor.grad, atol=2e-1, rtol=5e-2
        )
