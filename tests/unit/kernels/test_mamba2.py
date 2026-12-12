from __future__ import annotations

import copy
from typing import Any

import pytest
import torch

from kairots.kernels import HAS_TRITON
from kairots.kernels.mamba2 import selective_scan
from kairots.models.CGMambaNet import CGMambaNet
from kairots.runtime.statistics import model_statistics


def test_mamba2_cpu_fallback_and_validation() -> None:
    torch.manual_seed(1)
    values = torch.randn(2, 12, 4, 8)
    dt = torch.rand(2, 12, 4) * 0.1 + 0.01
    decay = -torch.rand(2, 12, 4) * 0.2
    b = torch.randn(2, 12, 16)
    c = torch.randn(2, 12, 16)

    auto_out = selective_scan(
        values=values, dt=dt, decay=decay, b=b, c=c, backend="auto"
    )
    pytorch_out = selective_scan(
        values=values, dt=dt, decay=decay, b=b, c=c, backend="pytorch"
    )
    torch.testing.assert_close(auto_out, pytorch_out)

    with pytest.raises(RuntimeError, match="CUDA"):
        selective_scan(values=values, dt=dt, decay=decay, b=b, c=c, backend="triton")

    with pytest.raises(ValueError, match="backend"):
        selective_scan(
            values=values,
            dt=dt,
            decay=decay,
            b=b,
            c=c,
            backend="cuda",  # type: ignore[arg-type]
        )


def test_cgmambanet_flop_counter_cpu() -> None:
    model = CGMambaNet(
        config=CGMambaNet.Config(
            input_length=160,
            input_channels=4,
            num_classes=2,
            patches=4,
            embedding=16,
            mamba_layers=2,
            state_size=16,
            head_dimension=16,
        )
    )
    stats = model_statistics(model=model, batch_x=torch.randn(1, 160, 4))
    assert stats["mult_adds"] > 0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="requires CUDA and Triton",
)
@pytest.mark.parametrize(
    ("batch_size", "length", "heads", "head_dimension", "state_size"),
    [
        (2, 1, 2, 16, 16),
        (2, 37, 4, 32, 32),
        (2, 160, 8, 50, 64),
        (1, 48, 2, 96, 80),
    ],
)
def test_mamba2_triton_matches_pytorch_forward_and_backward(
    batch_size: int,
    length: int,
    heads: int,
    head_dimension: int,
    state_size: int,
) -> None:
    torch.manual_seed(31)
    device = torch.device("cuda")
    values = torch.randn(batch_size, length, heads, head_dimension, device=device)
    dt = torch.rand(batch_size, length, heads, device=device) * 0.1 + 0.01
    decay = -torch.rand(batch_size, length, heads, device=device) * 0.25
    b = torch.randn(batch_size, length, state_size, device=device) * 0.5
    c = torch.randn(batch_size, length, state_size, device=device) * 0.5
    grad_target = torch.randn(batch_size, length, heads, head_dimension, device=device)

    ref_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (values, dt, decay, b, c)
    ]
    tri_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (values, dt, decay, b, c)
    ]

    ref_out = selective_scan(
        values=ref_inputs[0],
        dt=ref_inputs[1],
        decay=ref_inputs[2],
        b=ref_inputs[3],
        c=ref_inputs[4],
        backend="pytorch",
    )
    tri_out = selective_scan(
        values=tri_inputs[0],
        dt=tri_inputs[1],
        decay=tri_inputs[2],
        b=tri_inputs[3],
        c=tri_inputs[4],
        backend="triton",
    )
    torch.testing.assert_close(tri_out, ref_out, atol=1e-4, rtol=1e-4)

    (ref_out * grad_target).sum().backward()
    (tri_out * grad_target).sum().backward()
    for index, (tri_tensor, ref_tensor) in enumerate(
        zip(tri_inputs, ref_inputs, strict=True)
    ):
        assert tri_tensor.grad is not None and ref_tensor.grad is not None, index
        torch.testing.assert_close(
            tri_tensor.grad, ref_tensor.grad, atol=1e-3, rtol=1e-3
        )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="requires CUDA and Triton",
)
def test_cgmambanet_model_cuda_triton_parity_and_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(41)
    device = torch.device("cuda")
    config = CGMambaNet.Config(
        input_length=160,
        input_channels=4,
        num_classes=2,
        patches=4,
        embedding=100,
        mamba_layers=2,
        state_size=32,
        head_dimension=50,
        dropout=0.0,
    )
    triton_model = CGMambaNet(config=config).to(device)
    pytorch_model = copy.deepcopy(triton_model)
    for model in (triton_model, pytorch_model):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
    batch_x = torch.randn(2, 160, 4, device=device)
    grad_target = torch.randn(2, 2, device=device)

    tri_out = triton_model(batch_x=batch_x)

    import kairots.kernels.mamba2 as mamba2_mod

    monkeypatch.setattr(mamba2_mod, "should_use_triton", lambda **_: False)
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
    monkeypatch.setattr(mamba2_mod, "should_use_triton", lambda **_: False)
    pytorch_stats: dict[str, Any] = model_statistics(
        model=triton_model, batch_x=batch_x
    )
    assert auto_stats["mult_adds"] > 0
    assert auto_stats["mult_adds"] == pytorch_stats["mult_adds"]
