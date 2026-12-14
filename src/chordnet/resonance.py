"""Natural resonance compatibility R(omega) (spec v0.3.1 §4.3).

Contract for every resonance kind: omega (N,) positive -> R (N, N) float32 with
R = R^T, R_ii = 0, R_ij in [0, 1], finite, differentiable w.r.t. omega.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from chordnet.config import ResonanceConfig


def _inverse_softplus(y: float) -> float:
    return y + math.log(-math.expm1(-y))


class HarmonicResonance(nn.Module):
    """resonance.kind = harmonic_baseline.

    d_ij = -tau * logsumexp_{q in H_s}(-|log(w_i/w_j) - log q| / tau) + tau * log|H_s|
    R_ij = exp(-d_ij / sigma_r),  sigma_r = sigma_min + softplus(s) (learnable),  R_ii = 0

    H_s = H u {1/q}, deduplicated. The offset tau*log|H_s| makes d_ij >= 0, so
    R_ij lies in (0, 1]. For an exact harmonic ratio, d_ij is approximately
    tau*log|H_s|, so the attainable maximum of R is about exp(-tau*log|H_s|/sigma_r),
    not 1.
    """

    def __init__(self, cfg: ResonanceConfig):
        super().__init__()
        logs = {round(math.log(q), 12) for q in cfg.harmonic_ratios}
        logs |= {-v for v in logs}
        self.register_buffer("log_ratios", torch.tensor(sorted(logs), dtype=torch.float32))
        self.tau = cfg.temperature
        self.sigma_min = cfg.sigma_min
        self.sigma_raw = nn.Parameter(torch.tensor(_inverse_softplus(cfg.sigma - cfg.sigma_min)))

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.sigma_raw) + self.sigma_min

    def distance(self, omega: torch.Tensor) -> torch.Tensor:
        log_w = omega.float().log()
        diff = log_w[:, None] - log_w[None, :]
        dev = (diff[..., None] - self.log_ratios).abs()
        soft_min = -self.tau * torch.logsumexp(-dev / self.tau, dim=-1)
        return soft_min + self.tau * math.log(self.log_ratios.numel())

    def forward(self, omega: torch.Tensor) -> torch.Tensor:
        r = torch.exp(-self.distance(omega) / self.sigma)
        r = 0.5 * (r + r.T)  # remove rounding asymmetry
        return r * (1.0 - torch.eye(r.shape[0], device=r.device, dtype=r.dtype))


_IMPLEMENTED = {"harmonic_baseline": HarmonicResonance}


def build_resonance(cfg: ResonanceConfig) -> nn.Module:
    """Build the configured resonance model. Declared but unimplemented kinds raise; there is no fallback."""
    try:
        cls = _IMPLEMENTED[cfg.kind]
    except KeyError:
        raise NotImplementedError(
            f"resonance.kind={cfg.kind!r} is declared in spec v0.3.1 but not implemented yet; "
            f"implemented kinds: {sorted(_IMPLEMENTED)}. No fallback model is used."
        ) from None
    return cls(cfg)
