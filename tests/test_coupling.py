import dataclasses

import torch

from chordnet import DynamicCoupling, HarmonicResonance, apply_laplacian, laplacian


def _setup(cfg, **overrides):
    ccfg = dataclasses.replace(cfg.coupling, **overrides)
    n = 12
    coupling = DynamicCoupling(n, ccfg)
    r = HarmonicResonance(cfg.resonance)(torch.rand(n) * 30 + 1)
    return coupling, r, ccfg


def test_coupling_symmetric_nonnegative_zero_diag(cfg):
    coupling, r, ccfg = _setup(cfg)
    k, _ = coupling(torch.randn(5, ccfg.context_dim), r, None)
    assert torch.allclose(k, k.transpose(1, 2), atol=1e-7)
    assert (k >= 0).all() and (k <= 1).all()
    assert torch.all(torch.diagonal(k, dim1=1, dim2=2) == 0)


def test_laplacian_symmetric_psd_and_matvec(cfg):
    coupling, r, ccfg = _setup(cfg)
    k, _ = coupling(torch.randn(5, ccfg.context_dim), r, None)
    lap = laplacian(k.detach().double())
    assert torch.allclose(lap, lap.transpose(1, 2))
    assert torch.linalg.eigvalsh(lap).min() >= -1e-10
    x = torch.randn(5, k.shape[-1])
    assert torch.allclose(apply_laplacian(k, x), (laplacian(k) @ x.unsqueeze(-1)).squeeze(-1), atol=1e-5)


def test_gate_depends_on_context(cfg):
    coupling, r, ccfg = _setup(cfg)
    k1, _ = coupling(torch.randn(1, ccfg.context_dim), r, None)
    k2, _ = coupling(torch.randn(1, ccfg.context_dim), r, None)
    assert not torch.allclose(k1, k2)


def test_single_equation_ema_with_bounded_step(cfg):
    """G_t = G_{t-1} + clip((1 - rho)(G*_t - G_{t-1}), -delta, delta)."""
    rho, delta = 0.9, 0.01
    coupling, r, ccfg = _setup(cfg, ema_rho=rho, max_gate_delta=delta)
    _, g0 = coupling(torch.randn(3, ccfg.context_dim), r, None)
    ctx = torch.randn(3, ccfg.context_dim) * 5
    _, g1 = coupling(ctx, r, g0)
    expected = g0 + ((1 - rho) * (coupling.target_gate(ctx) - g0)).clamp(-delta, delta)
    assert torch.allclose(g1, expected, atol=1e-7)
    assert (g1 - g0).abs().max() <= delta + 1e-7


def test_plain_ema_when_delta_is_null(cfg):
    coupling, r, ccfg = _setup(cfg, ema_rho=0.9, max_gate_delta=None)
    ctx = torch.randn(3, ccfg.context_dim)
    _, g0 = coupling(ctx, r, None)
    target = coupling.target_gate(ctx * -3)
    _, g1 = coupling(ctx * -3, r, g0)
    assert torch.allclose(g1, 0.9 * g0 + 0.1 * target, atol=1e-6)


def test_first_gate_initialization_per_row(cfg):
    coupling, r, ccfg = _setup(cfg)
    ctx = torch.randn(2, ccfg.context_dim)
    _, g = coupling(ctx, r, None)
    assert torch.allclose(g, coupling.target_gate(ctx))  # fresh sequence: G_1 = G*_1

    prev = torch.rand(2, 12, 12)
    ready = torch.tensor([True, False])
    _, g = coupling(ctx, r, prev, ready)
    target = coupling.target_gate(ctx)
    assert torch.allclose(g[1], target[1])  # uninitialized row starts from its own gate
    assert torch.allclose(g[0], prev[0] + (1 - ccfg.ema_rho) * (target[0] - prev[0]), atol=1e-6)
