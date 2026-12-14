"""Behaviour specific to resonance.kind = harmonic_baseline (spec v0.3.1 §4.3).

The generic contract every kind must satisfy is in test_resonance_contract.py.
"""

import math

import torch

from chordnet import HarmonicResonance


def test_symmetric_ratio_set_is_deduplicated(cfg):
    res = HarmonicResonance(cfg.resonance)
    assert res.log_ratios.numel() == 9  # {1/5..1/2, 1, 2..5}
    assert torch.allclose(res.log_ratios, -res.log_ratios.flip(0))


def test_harmonic_ratios_resonate_more_than_inharmonic(cfg):
    res = HarmonicResonance(cfg.resonance)
    base = 10.0
    r = res(torch.tensor([base, 2 * base, math.sqrt(2) * base, base / 3]))
    assert r[0, 1] > r[0, 2]  # octave beats sqrt(2)
    assert r[0, 3] > r[0, 2]  # 1/3 handled like 3


def test_distance_is_nonnegative_and_offset_bounded(cfg):
    res = HarmonicResonance(cfg.resonance)
    d = res.distance(torch.rand(40) * 50 + 1)
    tau = cfg.resonance.temperature
    assert (d >= 0).all()
    exact = res.distance(torch.tensor([7.0, 14.0]))[0, 1]
    assert exact.item() <= tau * math.log(9) + 1e-6  # exact harmonic: d ~ tau*log|H_s|


def test_bandwidth_is_learnable(cfg):
    res = HarmonicResonance(cfg.resonance)
    res(torch.rand(16) * 30 + 1).sum().backward()
    assert torch.isfinite(res.sigma_raw.grad) and res.sigma_raw.grad != 0
    assert abs(res.sigma.item() - cfg.resonance.sigma) < 1e-6
