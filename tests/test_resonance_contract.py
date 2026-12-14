"""Resonance contract (spec v0.3.1 §4.3): every resonance.kind must pass these tests.

Declared kinds that are not implemented must fail loudly in build_resonance, never
fall back to another model.
"""

import dataclasses

import pytest
import torch

from chordnet import build_resonance
from chordnet.config import RESONANCE_KINDS
from chordnet.resonance import _IMPLEMENTED

IMPLEMENTED = [k for k in RESONANCE_KINDS if k in _IMPLEMENTED]
NOT_IMPLEMENTED = [k for k in RESONANCE_KINDS if k not in _IMPLEMENTED]


@pytest.fixture(params=IMPLEMENTED)
def res(request, cfg):
    torch.manual_seed(0)
    return build_resonance(dataclasses.replace(cfg.resonance, kind=request.param))


def _omega(n=24, seed=0):
    return torch.rand(n, generator=torch.Generator().manual_seed(seed)) * 50 + 0.5


def test_symmetric(res):
    r = res(_omega())
    assert torch.equal(r, r.T)


def test_zero_diagonal(res):
    assert torch.all(torch.diagonal(res(_omega())) == 0)


def test_finite(res):
    for omega in (_omega(), torch.tensor([1e-3, 1e3, 1.0, 1.0 + 1e-7]), torch.full((5,), 7.0)):
        assert torch.isfinite(res(omega)).all()


def test_nonnegative_and_at_most_one(res):
    r = res(_omega())
    assert (r >= 0).all() and (r <= 1).all()


def test_equal_frequencies_are_maximally_compatible(res):
    """Equal frequencies give the same affinity for every pair, at least that of any non-harmonic pair."""
    r_equal = res(torch.full((4,), 9.0))
    off = r_equal[~torch.eye(4, dtype=torch.bool)]
    assert torch.allclose(off, off[0].expand_as(off))
    ratios = torch.linspace(1.05, 1.95, 50)  # strictly between ratio 1 and 2
    sweep = torch.stack([res(torch.tensor([9.0, 9.0 * float(q)]))[0, 1] for q in ratios])
    assert (off[0] >= sweep).all()


@pytest.mark.parametrize("ratio", [0.2, 0.37, 0.5, 0.9, 1.1, 2.0, 2.7, 5.0])
def test_ratio_below_and_above_one_are_equivalent(res, ratio):
    up = res(torch.tensor([10.0, 10.0 * ratio]))[0, 1]
    down = res(torch.tensor([10.0, 10.0 / ratio]))[0, 1]
    assert torch.allclose(up, down, atol=1e-6)


def test_order_of_oscillators_does_not_matter(res):
    omega = _omega()
    perm = torch.randperm(omega.numel(), generator=torch.Generator().manual_seed(3))
    assert torch.allclose(res(omega)[perm][:, perm], res(omega[perm]), atol=1e-6)


def test_gradients_reach_frequencies(res):
    omega = _omega(16).requires_grad_()
    res(omega).sum().backward()
    assert torch.isfinite(omega.grad).all() and omega.grad.abs().sum() > 0


def test_deterministic_for_fixed_parameters(res):
    omega = _omega()
    assert torch.equal(res(omega), res(omega.clone()))


def test_output_dtype_is_fp32_under_autocast(res):
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert res(_omega()).dtype == torch.float32


@pytest.mark.parametrize("kind", NOT_IMPLEMENTED)
def test_unimplemented_kind_fails_loudly(cfg, kind):
    with pytest.raises(NotImplementedError, match=kind):
        build_resonance(dataclasses.replace(cfg.resonance, kind=kind))


def test_unknown_kind_is_rejected_by_config(cfg):
    with pytest.raises(ValueError, match="resonance.kind"):
        dataclasses.replace(cfg.resonance, kind="musical_intervals")


def test_every_declared_kind_is_covered():
    assert set(IMPLEMENTED) | set(NOT_IMPLEMENTED) == set(RESONANCE_KINDS)
    assert "harmonic_baseline" in IMPLEMENTED
