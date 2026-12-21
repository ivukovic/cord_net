"""Damped oscillator bank with Euler-Cromer integration (spec v0.3.1 §4.1, §4.5-4.7)."""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from chordnet.config import EULER_CROMER_BOUND, OscillatorConfig
from chordnet.coupling import apply_laplacian, laplacian


def _inverse_softplus(y: torch.Tensor) -> torch.Tensor:
    return y + torch.log(-torch.expm1(-y))


def omega_from_raw(raw: torch.Tensor, omega_min: float, omega_max: float) -> torch.Tensor:
    """omega = omega_min + (omega_max - omega_min) * sigmoid(raw)."""
    return omega_min + (omega_max - omega_min) * torch.sigmoid(raw)


def omega_to_raw(omega: torch.Tensor, omega_min: float, omega_max: float) -> torch.Tensor:
    return torch.logit((omega - omega_min) / (omega_max - omega_min))


def worst_case_coupled_omega_dt(omega_max: float, kappa: float, num_strings: int, dt: float) -> float:
    """Upper bound of sqrt(lambda_max(Omega^2 + kappa L)) * dt over every reachable omega and K.

    Weyl: lambda_max(Omega^2 + kappa L) <= omega_max^2 + kappa * lambda_max(L), and
    0 <= K_ij <= 1 gives lambda_max(L) <= 2 * max degree <= 2 (N - 1).
    """
    return math.sqrt(omega_max**2 + kappa * 2.0 * (num_strings - 1)) * dt


class OscillatorBank(nn.Module):
    """N damped oscillators driven by bounded input and linear Laplacian coupling.

    a = s * tanh(u) - 2 Z Omega v - Omega^2 x - kappa L x
    v <- v + dt a ;  x <- x + dt v      (S substeps per token, L fixed per token)

    omega = omega_min + (omega_max - omega_min) sigmoid(a),  omega_max = alpha * 2 / dt.
    Stability (spec §4.7) is checked on the coupled system, not on omega alone:
    - construction: worst-case sqrt(lambda_max(Omega^2 + kappa L)) * dt < 2 * beta;
    - runtime: exact lambda_max(Omega^2 + kappa L_t) and the spectral radius of the
      damped Euler-Cromer update matrix for the current K_t (stability_diagnostics).
    """

    def __init__(self, cfg: OscillatorConfig):
        super().__init__()
        self.cfg = cfg
        n = cfg.num_strings
        lo, hi = cfg.omega_token_init
        omega0 = torch.logspace(math.log10(lo), math.log10(hi), n) / cfg.token_duration
        self.omega_raw = nn.Parameter(
            omega_to_raw(omega0, cfg.omega_min, cfg.omega_max), requires_grad=cfg.learn_omega
        )
        zlo, zhi = cfg.zeta_init
        zeta0 = zlo + (zhi - zlo) * torch.rand(n)
        self.zeta_raw = nn.Parameter(_inverse_softplus(zeta0 - cfg.zeta_min))
        smin, smax = cfg.excitation_scale_bounds
        self.register_buffer("constant_scale", (omega0**2).clamp(smin, smax).mean(), persistent=False)
        calibrated = torch.ones(n)
        if cfg.excitation_scaling in ("calibrated", "calibrated_learned", "calibrated_global"):
            calibrated = self._calibrated_scale(omega0, zeta0, (omega0**2).clamp(smin, smax))
        # saved in checkpoints: it comes from the random initial zeta, not from any trained parameter
        self.register_buffer("calibrated_scale", calibrated)
        self._register_load_state_dict_pre_hook(self._keep_built_scale)
        if cfg.excitation_gain != 1.0 and cfg.excitation_scaling != "calibrated":
            raise ValueError(f"excitation_gain={cfg.excitation_gain} needs excitation_scaling=calibrated")
        if cfg.excitation_scaling == "calibrated_learned":
            self.log_scale = nn.Parameter(calibrated.log())
        if cfg.excitation_scaling == "calibrated_global":
            self.log_gain = nn.Parameter(torch.zeros(()))
        self._enforce(
            worst_case_coupled_omega_dt(cfg.omega_max, cfg.kappa, n, cfg.dt) < self.coupled_limit,
            "worst-case coupled omega*dt "
            f"{worst_case_coupled_omega_dt(cfg.omega_max, cfg.kappa, n, cfg.dt):.4f} >= 2*beta = "
            f"{self.coupled_limit:.4f} (omega_max={cfg.omega_max:.4g}, kappa={cfg.kappa}, N={n})",
        )

    def _keep_built_scale(self, state_dict, prefix, *args) -> None:
        """Checkpoints saved before calibrated_scale was persistent lack it: keep the value built here,
        which equals the trained one only if the model was built after set_seed(training seed) (B12 audit)."""
        state_dict.setdefault(prefix + "calibrated_scale", self.calibrated_scale)

    @property
    def coupled_limit(self) -> float:
        return EULER_CROMER_BOUND * self.cfg.coupled_stability_factor

    @property
    def omega(self) -> torch.Tensor:
        return omega_from_raw(self.omega_raw, self.cfg.omega_min, self.cfg.omega_max)

    @property
    def zeta(self) -> torch.Tensor:
        return F.softplus(self.zeta_raw) + self.cfg.zeta_min

    def excitation_scale(self) -> torch.Tensor:
        if self.cfg.excitation_scaling == "none":
            return torch.ones_like(self.omega)
        if self.cfg.excitation_scaling == "constant":
            return self.constant_scale * torch.ones_like(self.omega)
        smin, smax = self.cfg.excitation_scale_bounds
        if self.cfg.excitation_scaling == "calibrated":
            if self.cfg.excitation_gain == 1.0:
                return self.calibrated_scale
            return (self.calibrated_scale * self.cfg.excitation_gain).clamp(smin, smax)
        if self.cfg.excitation_scaling == "calibrated_learned":
            return self.log_scale.exp().clamp(smin, smax)
        if self.cfg.excitation_scaling == "calibrated_global":
            return (self.calibrated_scale * self.log_gain.exp()).clamp(smin, smax)
        return (self.omega**2).clamp(smin, smax)

    def _enforce(self, ok: bool, msg: str) -> None:
        if ok:
            return
        if self.cfg.stability_strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)

    @torch.no_grad()
    def _response_rms(self, omega: torch.Tensor, zeta: torch.Tensor, scale: torch.Tensor,
                      tokens: int = 200, batch: int = 64) -> torch.Tensor:
        """Per-mode RMS of x for the uncoupled bank driven by s * tanh(N(0,1)) per token.

        Uses its own generator so model initialisation consumes no global RNG.
        """
        gen = torch.Generator().manual_seed(0)
        x = torch.zeros(batch, omega.numel())
        v = torch.zeros_like(x)
        sq = torch.zeros(omega.numel())
        for t in range(tokens):
            force = scale * torch.tanh(torch.randn(batch, omega.numel(), generator=gen))
            for _ in range(self.cfg.substeps):
                v = v + self.cfg.dt * (force - 2 * zeta * omega * v - omega**2 * x)
                x = x + self.cfg.dt * v
            if t >= tokens // 2:
                sq += x.pow(2).mean(0)
        return (sq / (tokens - tokens // 2)).sqrt()

    def _calibrated_scale(self, omega: torch.Tensor, zeta: torch.Tensor, omega2: torch.Tensor) -> torch.Tensor:
        smin, smax = self.cfg.excitation_scale_bounds
        target = self._response_rms(omega, zeta, omega2).mean()
        unit = self._response_rms(omega, zeta, torch.ones_like(omega))
        return (target / unit).clamp(smin, smax)

    @torch.no_grad()
    def stability_diagnostics(self, k: torch.Tensor | None) -> dict[str, float]:
        """Frozen-coupling stability of one Euler-Cromer substep for K: (B, N, N) or None.

        omega_eff_dt    = sqrt(lambda_max(Omega^2 + kappa L)) * dt, max over rows (undamped measure)
        spectral_radius = rho(M), M = [[I - h^2 A, h (I - h C)], [-h A, I - h C]],
                          A = Omega^2 + kappa L, C = 2 Z Omega, h = dt; max over rows
        Frozen-matrix stability does not by itself guarantee stability under time-varying K.
        """
        omega, zeta, h = self.omega.double(), self.zeta.double(), self.cfg.dt
        n = omega.numel()
        a = torch.diag(omega**2).expand(1 if k is None else k.shape[0], n, n)
        if k is not None and self.cfg.kappa > 0:
            a = a + self.cfg.kappa * laplacian(k.double())
        omega_eff_dt = torch.linalg.eigvalsh(a)[..., -1].clamp_min(0).sqrt().max().item() * h
        eye = torch.eye(n, dtype=torch.float64, device=a.device).expand_as(a)
        damp = eye - h * torch.diag(2 * zeta * omega)
        m = torch.cat(
            [torch.cat([eye - h * h * a, h * damp.expand_as(a)], -1), torch.cat([-h * a, damp.expand_as(a)], -1)],
            -2,
        )
        rho = torch.linalg.eigvals(m).abs().max().item()
        return {
            "omega_eff_dt": omega_eff_dt,
            "coupled_limit": self.coupled_limit,
            "spectral_radius": rho,
            "stable": omega_eff_dt < self.coupled_limit and rho < 1.0,
        }

    def check_runtime_stability(self, k: torch.Tensor | None) -> dict[str, float]:
        diag = self.stability_diagnostics(k)
        self._enforce(
            diag["stable"],
            f"runtime stability violated: omega_eff*dt={diag['omega_eff_dt']:.4f} "
            f"(limit {diag['coupled_limit']:.4f}), spectral radius={diag['spectral_radius']:.6f} (limit 1)",
        )
        return diag

    def acceleration(
        self, x: torch.Tensor, v: torch.Tensor, force_in: torch.Tensor, k: torch.Tensor | None
    ) -> torch.Tensor:
        omega, zeta = self.omega, self.zeta
        a = force_in - 2.0 * zeta * omega * v - omega**2 * x
        if k is not None and self.cfg.kappa > 0:
            a = a - self.cfg.kappa * apply_laplacian(k, x)
        return a

    def token_map(self) -> tuple[torch.Tensor, ...]:
        """Uncoupled bank (kappa = 0): the S substeps of one token as one affine map per mode.

        One substep is [x; v] <- A [x; v] + [dt^2; dt] f with
        A = [[1 - dt^2 w^2, dt (1 - dt c)], [-dt w^2, 1 - dt c]], c = 2 zeta omega. The force
        f = s * tanh(u) is constant over the token, so S substeps are [x; v] <- P [x; v] + g tanh(u),
        P = A^S, g = s (I + A + ... + A^(S-1)) [dt^2; dt]. Returns (p11, p12, p21, p22, g1, g2), each (N,).
        The same map as the substep loop, up to rounding; the caller computes it once per chunk
        (oscillator.integrator = closed_form).
        """
        omega, dt = self.omega, self.cfg.dt
        c, w2 = 2.0 * self.zeta * omega, omega**2
        a11, a12, a21, a22 = 1.0 - dt * dt * w2, dt * (1.0 - dt * c), -dt * w2, 1.0 - dt * c
        one, zero = torch.ones_like(omega), torch.zeros_like(omega)
        p11, p12, p21, p22, g1, g2 = one, zero, zero, one, zero, zero
        for _ in range(self.cfg.substeps):
            g1, g2 = a11 * g1 + a12 * g2 + dt * dt, a21 * g1 + a22 * g2 + dt
            p11, p12, p21, p22 = (a11 * p11 + a12 * p21, a11 * p12 + a12 * p22,
                                  a21 * p11 + a22 * p21, a21 * p12 + a22 * p22)
        scale = self.excitation_scale()
        return p11, p12, p21, p22, scale * g1, scale * g2

    def forward(
        self, x: torch.Tensor, v: torch.Tensor, u: torch.Tensor, k: torch.Tensor | None,
        token_map: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate one token. x, v, u: (B, N); k: (B, N, N) or None. FP32 throughout.

        token_map: result of token_map() for the uncoupled bank; replaces the substep loop.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, v = x.float(), v.float()
            if token_map is not None:
                p11, p12, p21, p22, g1, g2 = token_map
                th = torch.tanh(u.float())
                return p11 * x + p12 * v + g1 * th, p21 * x + p22 * v + g2 * th
            k = None if k is None else k.float()
            force_in = self.excitation_scale() * torch.tanh(u.float())
            for _ in range(self.cfg.substeps):
                v = v + self.cfg.dt * self.acceleration(x, v, force_in, k)
                x = x + self.cfg.dt * v
        return x, v


class AmplitudeNormalizer(nn.Module):
    """ema_t = mu * ema_{t-1} + (1 - mu) * stopgrad(x_t)^2 ;  x_hat_t = x_t / sqrt(eps + ema_t).

    One EMA per batch row and per string, kept in the recurrent state (spec §4.6, §7).
    """

    def __init__(self, momentum: float, eps: float):
        super().__init__()
        self.momentum = momentum
        self.eps = eps

    def forward(self, x: torch.Tensor, ema: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=x.device.type, enabled=False):
            ema = self.momentum * ema + (1.0 - self.momentum) * x.detach().float() ** 2
            return x.float() / torch.sqrt(self.eps + ema), ema
