"""Dynamic low-rank coupling gate, rate limiting and graph Laplacian (spec §4.4)."""

from __future__ import annotations

import math

import torch
from torch import nn

from chordnet.config import CouplingConfig


def laplacian(k: torch.Tensor) -> torch.Tensor:
    """L = D - K for K of shape (..., N, N). Used by diagnostics and tests."""
    return torch.diag_embed(k.sum(-1)) - k


def apply_laplacian(k: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """L x without materializing L. k: (B, N, N), x: (B, N)."""
    return k.sum(-1) * x - torch.bmm(k, x.unsqueeze(-1)).squeeze(-1)


class DynamicCoupling(nn.Module):
    """K_t = R * G_t with a rank-r gate and a single rate-limited EMA state.

    G*_t = sigmoid(b0 + q_i^T q_j / sqrt(r)),  q = reshape(W g_t)  (B, N, r)
    G_t  = G_{t-1} + clip((1 - rho) * (G*_t - G_{t-1}), -delta, delta)

    delta = None gives the plain EMA step. A row that is not initialized (first
    token of a document, or after reset) uses G_{t-1} := G*_t, so G_t = G*_t.
    """

    def __init__(self, num_strings: int, cfg: CouplingConfig):
        super().__init__()
        self.n = num_strings
        self.rank = cfg.rank
        self.bias = cfg.bias
        self.rho = cfg.ema_rho
        self.max_delta = cfg.max_gate_delta
        self.proj = nn.Linear(cfg.context_dim, num_strings * cfg.rank)

    def target_gate(self, context: torch.Tensor) -> torch.Tensor:
        q = self.proj(context)  # eligible for autocast
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = q.float().view(-1, self.n, self.rank)
            return torch.sigmoid(self.bias + q @ q.transpose(1, 2) / math.sqrt(self.rank))

    def forward(
        self,
        context: torch.Tensor,
        resonance: torch.Tensor,
        gate_prev: torch.Tensor | None,
        gate_ready: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (K_t, G_t). Called once per token; K_t is reused for all substeps.

        gate_prev: (B, N, N) or None (no row initialized).
        gate_ready: (B,) bool; False rows initialize from their own target gate.
        """
        target = self.target_gate(context)
        with torch.autocast(device_type=target.device.type, enabled=False):
            if gate_prev is None:
                prev = target
            elif gate_ready is None:
                prev = gate_prev.float()
            else:
                prev = torch.where(gate_ready.view(-1, 1, 1), gate_prev.float(), target)
            step = (1.0 - self.rho) * (target - prev)
            if self.max_delta is not None:
                step = step.clamp(-self.max_delta, self.max_delta)
            gate = prev + step
            eye = torch.eye(self.n, device=gate.device, dtype=gate.dtype)
            k = resonance.float() * gate * (1.0 - eye)
        return k, gate
