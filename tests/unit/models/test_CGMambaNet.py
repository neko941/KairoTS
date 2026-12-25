"""CG-MambaNet (arXiv:2606.08226v1): shapes per ablation, the 928-parameter front-end, the GCN normalization, the exact scan and parity with mamba_ssm."""

import pytest
import torch

from kairots.kernels.mamba2.reference import selective_scan_reference
from kairots.layers.EEGMambaEncoder import _Mamba2
from kairots.models.CGMambaNet import _GCN, CGMambaNet, _FrontEnd


@pytest.mark.parametrize("components", ["full", "cnn", "baseline"])
def test_every_ablation_scores_a_window(components: str) -> None:
    model = CGMambaNet(
        config=CGMambaNet.Config(components=components, mamba_layers=2)  # pyright: ignore[reportArgumentType]
    ).eval()
    scores = model(batch_x=torch.randn(2, 2000, 16))
    assert scores.shape == (2, 2)
    assert (scores[:, 0] == 0).all()
    assert (model.front_end is None) == (components == "baseline")
    assert (model.gcn is None) == (components != "full")


def test_front_end_has_the_papers_928_parameters_and_keeps_patches_apart() -> None:
    front_end = _FrontEnd(channels=16).eval()
    assert sum(p.numel() for p in front_end.parameters()) == 928
    x = torch.randn(1, 16, 10, 200)
    changed = x.clone()
    changed[:, :, 3] += 1.0
    difference = (
        (front_end(windows=changed) - front_end(windows=x)).abs().sum(dim=(0, 1, 3))
    )
    assert difference[3] > 0
    assert difference[torch.arange(10) != 3].max() == 0


def test_gcn_starts_uniform_and_normalizes_symmetrically() -> None:
    gcn = _GCN(channels=4, width=8)
    assert (gcn.adjacency == 1).all()
    adjacency = gcn.normalized()
    # A + I is all ones but a doubled diagonal: degree 5.
    assert torch.allclose(adjacency, (torch.ones(4, 4) + torch.eye(4)) / 5)


def test_quadratic_scan_matches_the_recurrence() -> None:
    generator = torch.Generator().manual_seed(0)
    batch, length, heads, width, state = 2, 7, 3, 4, 5
    x = torch.randn(batch, length, heads, width, generator=generator)
    dt = torch.rand(batch, length, heads, generator=generator)
    decay = -torch.rand(batch, length, heads, generator=generator)
    b = torch.randn(batch, length, state, generator=generator)
    c = torch.randn(batch, length, state, generator=generator)
    hidden = torch.zeros(batch, heads, width, state)
    expected = []
    for step in range(length):
        hidden = decay[:, step, :, None, None].exp() * hidden + (
            dt[:, step, :, None, None]
            * x[:, step, :, :, None]
            * b[:, step, None, None, :]
        )
        expected.append(torch.einsum("bhpn,bn->bhp", hidden, c[:, step]))
    actual = selective_scan_reference(values=x, dt=dt, decay=decay, b=b, c=c)
    assert torch.allclose(actual, torch.stack(expected, dim=1), atol=1e-5)


def test_mamba2_matches_mamba_ssm() -> None:
    mamba_ssm = pytest.importorskip("mamba_ssm")
    if not torch.cuda.is_available():
        pytest.skip("mamba_ssm kernels need CUDA")
    reference = mamba_ssm.Mamba2(d_model=200, d_state=64, headdim=50).cuda().eval()
    ours = _Mamba2(width=200, state_size=64, head_dimension=50).cuda().eval()
    ours.load_state_dict(reference.state_dict())
    u = torch.randn(2, 160, 200, device="cuda")
    with torch.no_grad():
        assert torch.allclose(ours(u=u), reference(u), atol=2e-3, rtol=2e-3)
