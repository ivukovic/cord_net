import dataclasses
import math

import pytest
import torch

from chordnet import (
    AmplitudeNormalizer,
    DynamicCoupling,
    OscillatorBank,
    HarmonicResonance,
    energy,
    laplacian,
    worst_case_coupled_omega_dt,
)
from chordnet.oscillator import omega_to_raw


def _bank(cfg, **overrides):
    return OscillatorBank(dataclasses.replace(cfg.oscillator, **overrides))


def _set_omega(bank, value):
    c = bank.cfg
    bank.omega_raw.data.copy_(omega_to_raw(torch.as_tensor(value, dtype=torch.float32), c.omega_min, c.omega_max))


def _set_zeta(bank, value):
    y = torch.as_tensor(value, dtype=torch.float32) - bank.cfg.zeta_min
    bank.zeta_raw.data.copy_(y + torch.log(-torch.expm1(-y)))


def _random_k(n, batch=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.rand(batch, n, n, generator=g)
    k = 0.5 * (k + k.transpose(1, 2))
    return k * (1 - torch.eye(n))


# --- parameterization ----------------------------------------------------------


def test_frequency_and_damping_positive_even_for_extreme_params(cfg):
    bank = _bank(cfg)
    bank.omega_raw.data.fill_(-100.0)
    bank.zeta_raw.data.fill_(-100.0)
    assert (bank.omega >= cfg.oscillator.omega_min).all()
    assert (bank.zeta >= cfg.oscillator.zeta_min).all()


def test_frequency_cap_holds_for_any_parameter_value(cfg):
    osc = cfg.oscillator
    assert osc.omega_max == pytest.approx(osc.omega_max_factor * 2 / osc.dt)
    bank = _bank(cfg)
    bank.omega_raw.data.fill_(100.0)
    assert (bank.omega <= osc.omega_max).all()
    assert (bank.omega * osc.dt <= 2 * osc.omega_max_factor + 1e-6).all()


def test_frequency_cap_survives_optimization(cfg):
    bank = _bank(cfg)
    opt = torch.optim.SGD(bank.parameters(), lr=1e3)
    for _ in range(20):
        opt.zero_grad()
        (-bank.omega.sum()).backward()  # push frequencies up as hard as possible
        opt.step()
    assert (bank.omega <= cfg.oscillator.omega_max).all()


def test_initial_frequency_coverage(cfg):
    bank = _bank(cfg)
    scaled = bank.omega.detach() * cfg.oscillator.token_duration
    lo, hi = cfg.oscillator.omega_token_init
    assert torch.allclose(scaled.min(), torch.tensor(lo), rtol=1e-4)
    assert torch.allclose(scaled.max(), torch.tensor(hi), rtol=1e-4)
    assert scaled.unique().numel() == cfg.oscillator.num_strings
    zeta = bank.zeta.detach()
    assert zeta.min() >= cfg.oscillator.zeta_init[0] - 1e-6 and zeta.max() <= cfg.oscillator.zeta_init[1] + 1e-6


# --- integration accuracy ------------------------------------------------------


def test_matches_analytic_damped_oscillator(cfg):
    bank = _bank(cfg, num_strings=2, excitation_scaling="none")
    w, z = 10.0, 0.02
    _set_omega(bank, [w, w])
    _set_zeta(bank, [z, z])
    x, v = torch.tensor([[1.0, 1.0]]), torch.zeros(1, 2)
    u = torch.zeros(1, 2)
    tokens = 25
    with torch.no_grad():
        for _ in range(tokens):
            x, v = bank(x, v, u, None)
    t = tokens * cfg.oscillator.token_duration
    wd = w * math.sqrt(1 - z * z)
    exact = math.exp(-z * w * t) * (math.cos(wd * t) + z * w / wd * math.sin(wd * t))
    assert abs(x[0, 0].item() - exact) < 0.05


# --- energy diagnostics (spec Â§4.8, three cases) -------------------------------


def test_case1_fixed_coupling_unforced_energy_decays(cfg):
    bank = _bank(cfg, num_strings=8)
    k = _random_k(8)
    x, v = torch.randn(1, 8), torch.randn(1, 8)
    u = torch.zeros(1, 8)
    energies = []
    with torch.no_grad():
        for _ in range(200):
            energies.append(energy(x, v, bank.omega, cfg.oscillator.kappa, k).item())
            x, v = bank(x, v, u, k)
    e = torch.tensor(energies)
    assert e.max() <= e[0] * 1.2  # Euler-Cromer shadow-energy wiggle, no growth
    windows = e.view(10, 20).mean(1)
    assert torch.all(windows[1:] < windows[:-1])
    assert e[-1] < 1e-3 * e[0]


def test_case2_input_excitation_injects_energy(cfg):
    bank = _bank(cfg, num_strings=8)
    k = _random_k(8)
    x, v = torch.zeros(1, 8), torch.zeros(1, 8)
    with torch.no_grad():
        for _ in range(20):
            x, v = bank(x, v, torch.ones(1, 8), k)
    assert energy(x, v, bank.omega, cfg.oscillator.kappa, k).item() > 0


def test_case3_time_varying_coupling_can_raise_energy_without_input(cfg):
    bank = _bank(cfg, num_strings=8)
    k_weak = 0.01 * _random_k(8, seed=1)
    k_strong = _random_k(8, seed=2)
    x, v = torch.randn(1, 8), torch.randn(1, 8)
    with torch.no_grad():
        x, v = bank(x, v, torch.zeros(1, 8), k_weak)
    before = energy(x, v, bank.omega, cfg.oscillator.kappa, k_weak)
    after_switch = energy(x, v, bank.omega, cfg.oscillator.kappa, k_strong)
    assert after_switch > before  # same state, larger L: the fixed-L energy is not monotone


# --- stability -----------------------------------------------------------------


def test_init_range_outside_cap_is_rejected(cfg):
    with pytest.raises(ValueError, match="omega_token_init"):
        _bank(cfg, substeps=1)  # omega_init up to 3/0.005 = 600 > omega_max = 320


def test_stability_check_fails_fast_when_strict(cfg):
    with pytest.raises(ValueError, match="2\\*beta"):
        _bank(cfg, kappa=1e4)  # sqrt(320^2 + 1e4 * 62) * 0.005 = 4.25 >= 1.9


def test_stability_check_warns_when_not_strict(cfg):
    with pytest.warns(RuntimeWarning):
        _bank(cfg, kappa=1e4, stability_strict=False)


def test_exact_coupled_spectrum_matches_eigendecomposition(cfg):
    bank = _bank(cfg)
    k = _random_k(cfg.oscillator.num_strings, batch=2)
    diag = bank.stability_diagnostics(k)
    a = torch.diag(bank.omega.detach().double() ** 2) + cfg.oscillator.kappa * laplacian(k.double())
    expected = torch.linalg.eigvalsh(a)[..., -1].max().sqrt().item() * cfg.oscillator.dt
    assert diag["omega_eff_dt"] == pytest.approx(expected, rel=1e-9)
    assert diag["stable"] and diag["spectral_radius"] < 1.0


def test_worst_case_bound_dominates_exact_spectrum(cfg):
    osc = cfg.oscillator
    bank = _bank(cfg)
    bank.omega_raw.data.fill_(100.0)  # every omega at the cap
    k = torch.ones(1, osc.num_strings, osc.num_strings) * (1 - torch.eye(osc.num_strings))  # max coupling
    exact = bank.stability_diagnostics(k)["omega_eff_dt"]
    assert exact <= worst_case_coupled_omega_dt(osc.omega_max, osc.kappa, osc.num_strings, osc.dt) + 1e-9


def test_spectral_radius_matches_scalar_euler_cromer_theory(cfg):
    """Scalar damped Euler-Cromer is stable iff (w h)^2 + 4 zeta (w h) < 4 (Jury criterion)."""
    bank = _bank(cfg, num_strings=2, kappa=0.0)
    h = cfg.oscillator.dt
    for w, z in [(300.0, 0.05), (300.0, 0.3)]:
        _set_omega(bank, [w, w])
        _set_zeta(bank, [z, z])
        wh = w * h
        theory_stable = wh**2 + 4 * z * wh < 4
        assert (bank.stability_diagnostics(None)["spectral_radius"] < 1.0) == theory_stable, (w, z)


def test_cap_alone_is_not_sufficient_with_damping(cfg):
    """Documented limitation: omega*dt <= 1.6 is unstable for zeta >~ 0.225 at the cap."""
    bank = _bank(cfg, num_strings=2, kappa=0.0, stability_strict=False)
    _set_omega(bank, [319.0, 319.0])
    _set_zeta(bank, [0.3, 0.3])
    with pytest.warns(RuntimeWarning, match="spectral radius"):
        diag = bank.check_runtime_stability(None)
    assert diag["spectral_radius"] > 1.0 and not diag["stable"]


def test_gate_rate_limit_bounds_coupling_change(cfg):
    """|K_t - K_{t-1}| <= min(1 - rho, delta) elementwise, for fixed R."""
    n = cfg.oscillator.num_strings
    for delta in (None, 0.02):
        coupling = DynamicCoupling(n, dataclasses.replace(cfg.coupling, max_gate_delta=delta))
        r = HarmonicResonance(cfg.resonance)(_bank(cfg).omega).detach()
        bound = min(1 - cfg.coupling.ema_rho, delta or 1.0)
        k_prev, gate = None, None
        with torch.no_grad():
            for _ in range(50):
                k, gate = coupling(5 * torch.randn(4, cfg.coupling.context_dim), r, gate)
                if k_prev is not None:
                    assert (k - k_prev).abs().max() <= bound + 1e-6
                k_prev = k


def test_long_random_drive_stays_finite_and_bounded(cfg):
    n = cfg.oscillator.num_strings
    bank = _bank(cfg)
    res = HarmonicResonance(cfg.resonance)
    coupling = DynamicCoupling(n, cfg.coupling)
    x, v, gate = torch.zeros(4, n), torch.zeros(4, n), None
    peak = 0.0
    with torch.no_grad():
        r = res(bank.omega)
        for _ in range(2000):
            k, gate = coupling(torch.randn(4, cfg.coupling.context_dim), r, gate)
            x, v = bank(x, v, 3 * torch.randn(4, n), k)
            peak = max(peak, x.abs().max().item())
    assert torch.isfinite(x).all() and torch.isfinite(v).all()
    assert peak < 100


# --- amplitude normalization (spec Â§4.6) ---------------------------------------


def _static_response(bank, tokens=400):
    n = bank.cfg.num_strings
    x, v = torch.zeros(1, n), torch.zeros(1, n)
    with torch.no_grad():
        for _ in range(tokens):
            x, v = bank(x, v, torch.full((1, n), 0.5), None)
    return x[0]


def test_unscaled_static_response_favors_low_frequencies(cfg):
    x = _static_response(_bank(cfg, excitation_scaling="none"))
    ratio = (x[0] / x[-1]).item()
    assert ratio == pytest.approx(36.0, rel=0.05)  # (omega_hi / omega_lo)^2 = 6^2


def test_omega2_scaling_equalizes_static_response(cfg):
    x = _static_response(_bank(cfg, excitation_scaling="omega2"))
    assert torch.allclose(x, torch.full_like(x, math.tanh(0.5)), rtol=0.02)


def test_normalizer_brings_amplitudes_to_unit_rms(cfg):
    norm = AmplitudeNormalizer(cfg.oscillator.amp_ema_momentum, cfg.oscillator.amp_eps)
    # Amplitudes with x^2 near amp_eps (1e-6) are deliberately not amplified: eps is a floor.
    amps = torch.logspace(-2, 1, 16)
    ema = torch.ones(1, 16)
    out = []
    # Starting from amp_ema=1, a 1e-3 amplitude needs ~ln(1e6)/(1-momentum) ~ 1400 tokens.
    for t in range(4000):
        x = (amps * math.sin(0.3 * t)).unsqueeze(0)
        x_hat, ema = norm(x, ema)
        out.append(x_hat)
    rms = torch.stack(out[-500:]).pow(2).mean(0).sqrt()
    assert ((rms > 0.8) & (rms < 1.25)).all()
    assert not ema.requires_grad


# --- gradients and dtype -------------------------------------------------------


def test_gradients_flow_through_integration(cfg):
    n = cfg.oscillator.num_strings
    bank, res, coupling = _bank(cfg), HarmonicResonance(cfg.resonance), DynamicCoupling(n, cfg.coupling)
    x, v, gate = torch.zeros(2, n), torch.zeros(2, n), None
    r = res(bank.omega)
    for _ in range(5):
        k, gate = coupling(torch.randn(2, cfg.coupling.context_dim), r, gate)
        x, v = bank(x, v, torch.randn(2, n), k)
    (x.pow(2).sum() + v.pow(2).sum()).backward()
    for p in (bank.omega_raw, bank.zeta_raw, res.sigma_raw, coupling.proj.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_states_stay_fp32_under_bf16_autocast(cfg):
    n = cfg.oscillator.num_strings
    bank, coupling = _bank(cfg), DynamicCoupling(n, cfg.coupling)
    r = HarmonicResonance(cfg.resonance)(bank.omega)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        k, gate = coupling(torch.randn(2, cfg.coupling.context_dim), r, None)
        x, v = bank(torch.zeros(2, n), torch.zeros(2, n), torch.randn(2, n), k)
    assert k.dtype == gate.dtype == x.dtype == v.dtype == torch.float32


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_runs_on_cuda(cfg):
    n = cfg.oscillator.num_strings
    dev = torch.device("cuda")
    bank, coupling = _bank(cfg).to(dev), DynamicCoupling(n, cfg.coupling).to(dev)
    r = HarmonicResonance(cfg.resonance).to(dev)(bank.omega)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        k, _ = coupling(torch.randn(2, cfg.coupling.context_dim, device=dev), r, None)
        x, v = bank(torch.zeros(2, n, device=dev), torch.zeros(2, n, device=dev), torch.randn(2, n, device=dev), k)
    assert x.is_cuda and x.dtype == torch.float32 and torch.isfinite(x).all()


def test_learn_omega_false_freezes_frequencies():
    import dataclasses
    from chordnet import load_config
    from chordnet.oscillator import OscillatorBank

    cfg = load_config("configs/assoc.yaml").model.oscillator
    assert OscillatorBank(cfg).omega_raw.requires_grad
    frozen = OscillatorBank(dataclasses.replace(cfg, learn_omega=False))
    assert not frozen.omega_raw.requires_grad
    assert frozen.zeta_raw.requires_grad


def test_constant_excitation_is_one_scalar_matching_mean_init_scale():
    import dataclasses
    from chordnet import load_config
    from chordnet.oscillator import OscillatorBank

    cfg = load_config("configs/assoc.yaml").model.oscillator
    per_mode = OscillatorBank(cfg).excitation_scale()
    const = OscillatorBank(dataclasses.replace(cfg, excitation_scaling="constant")).excitation_scale()
    assert torch.allclose(const, const[0].expand_as(const))
    assert torch.allclose(const.mean(), per_mode.mean())


def test_calibrated_excitation_equalises_simulated_response():
    import dataclasses
    from chordnet import load_config
    from chordnet.oscillator import OscillatorBank

    cfg = dataclasses.replace(load_config("configs/assoc.yaml").model.oscillator, excitation_scaling="calibrated")
    torch.manual_seed(0)
    state = torch.random.get_rng_state()
    bank = OscillatorBank(cfg)
    torch.manual_seed(0)
    ref = OscillatorBank(dataclasses.replace(cfg, excitation_scaling="omega2"))
    assert torch.equal(bank.zeta_raw, ref.zeta_raw)  # calibration consumes no global RNG
    rms = bank._response_rms(bank.omega, bank.zeta, bank.excitation_scale())
    assert (rms.max() / rms.min()) < 1.05
    del state


def test_calibrated_learned_starts_at_calibrated_scale_and_trains():
    import dataclasses
    from chordnet import load_config
    from chordnet.oscillator import OscillatorBank

    cfg = load_config("configs/assoc.yaml").model.oscillator
    torch.manual_seed(0)
    fixed = OscillatorBank(dataclasses.replace(cfg, excitation_scaling="calibrated"))
    torch.manual_seed(0)
    learned = OscillatorBank(dataclasses.replace(cfg, excitation_scaling="calibrated_learned"))
    assert torch.equal(fixed.zeta_raw, learned.zeta_raw)
    assert torch.allclose(learned.excitation_scale(), fixed.excitation_scale(), rtol=1e-5)
    assert learned.log_scale.requires_grad
    learned.excitation_scale().sum().backward()
    assert learned.log_scale.grad is not None and learned.log_scale.grad.abs().sum() > 0
    assert not any(n == "log_scale" for n, _ in fixed.named_parameters())


def test_calibrated_global_starts_at_calibrated_and_scale_decay_groups():
    import dataclasses
    import sys
    sys.path.insert(0, "experiments")
    from assoc_recall import _param_groups
    from chordnet import load_config
    from chordnet.model import ChordNet
    from chordnet.oscillator import OscillatorBank

    cfg = load_config("configs/assoc.yaml").model
    osc = cfg.oscillator
    torch.manual_seed(0)
    fixed = OscillatorBank(dataclasses.replace(osc, excitation_scaling="calibrated"))
    torch.manual_seed(0)
    glob = OscillatorBank(dataclasses.replace(osc, excitation_scaling="calibrated_global"))
    assert torch.allclose(glob.excitation_scale(), fixed.excitation_scale(), rtol=1e-6)
    glob.excitation_scale().sum().backward()
    assert glob.log_gain.grad.abs() > 0 and glob.log_gain.numel() == 1
    for mode, name in [("calibrated_global", "log_gain"), ("calibrated_learned", "log_scale")]:
        m = dataclasses.replace(cfg, oscillator=dataclasses.replace(osc, excitation_scaling=mode, scale_decay=False))
        groups = _param_groups(ChordNet(m), m)
        zero = [g for g in groups if g.get("weight_decay") == 0.0]
        assert len(zero) == 1 and len(zero[0]["params"]) == 1
    m = dataclasses.replace(cfg, oscillator=dataclasses.replace(osc, excitation_scaling="calibrated_global"))
    assert not isinstance(_param_groups(ChordNet(m), m), list)


def test_fixed_excitation_gain_scales_calibrated_and_is_rejected_elsewhere():
    import dataclasses
    import pytest
    from chordnet import load_config
    from chordnet.oscillator import OscillatorBank

    osc = dataclasses.replace(load_config("configs/assoc.yaml").model.oscillator, excitation_scaling="calibrated")
    torch.manual_seed(0)
    base = OscillatorBank(osc)
    torch.manual_seed(0)
    scaled = OscillatorBank(dataclasses.replace(osc, excitation_gain=0.15))
    assert torch.allclose(scaled.excitation_scale(), 0.15 * base.excitation_scale())
    assert not any(p.requires_grad and "scale" in n for n, p in scaled.named_parameters())
    with pytest.raises(ValueError):
        OscillatorBank(dataclasses.replace(osc, excitation_scaling="omega2", excitation_gain=0.15))


def test_closed_form_token_map_matches_substep_loop(cfg):
    bank = _bank(cfg, kappa=0.0)
    gen = torch.Generator().manual_seed(0)
    x, v = torch.randn(4, bank.cfg.num_strings, generator=gen), torch.randn(4, bank.cfg.num_strings, generator=gen)
    xs, vs = x, v
    token_map = bank.token_map()
    for _ in range(40):  # 40 tokens: rounding must not accumulate
        u = torch.randn(4, bank.cfg.num_strings, generator=gen)
        x, v = bank(x, v, u, None)
        xs, vs = bank(xs, vs, u, None, token_map)
    torch.testing.assert_close(xs, x, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(vs, v, rtol=1e-4, atol=1e-4)
    # gradients reach zeta through the closed-form map as through the loop
    g_loop, = torch.autograd.grad(x.pow(2).sum(), bank.zeta_raw)
    g_map, = torch.autograd.grad(xs.pow(2).sum(), bank.zeta_raw)
    torch.testing.assert_close(g_map, g_loop, rtol=1e-3, atol=1e-5)


def test_closed_form_integrator_needs_uncoupled_bank(cfg):
    with pytest.raises(ValueError, match="closed_form"):
        dataclasses.replace(cfg.oscillator, integrator="closed_form", kappa=1.0)


def test_calibrated_scale_is_saved_and_old_checkpoints_keep_the_built_one(cfg):
    torch.manual_seed(1)
    src = _bank(cfg, excitation_scaling="calibrated")
    assert "calibrated_scale" in src.state_dict()
    torch.manual_seed(2)  # another initial zeta, so another calibrated scale
    dst = _bank(cfg, excitation_scaling="calibrated")
    built = dst.calibrated_scale.clone()
    assert not torch.allclose(built, src.calibrated_scale)
    legacy = {k: v for k, v in src.state_dict().items() if k != "calibrated_scale"}
    dst.load_state_dict(legacy)  # saved before the buffer was persistent
    torch.testing.assert_close(dst.calibrated_scale, built)
    dst.load_state_dict(src.state_dict())
    torch.testing.assert_close(dst.calibrated_scale, src.calibrated_scale)
