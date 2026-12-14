"""Numerical diagnostics (spec §4.7, §4.8)."""

from __future__ import annotations

import torch

from chordnet.coupling import apply_laplacian


def energy(
    x: torch.Tensor, v: torch.Tensor, omega: torch.Tensor, kappa: float, k: torch.Tensor | None
) -> torch.Tensor:
    """E = 1/2 v^T v + 1/2 x^T (Omega^2 + kappa L) x per batch row, in FP32.

    Meaningful as a Lyapunov-style quantity only for fixed K and no input. With
    input or time-varying K the system exchanges energy with its drive.
    """
    x, v, omega = x.float(), v.float(), omega.float()
    e = 0.5 * (v**2).sum(-1) + 0.5 * (omega**2 * x**2).sum(-1)
    if k is not None and kappa > 0:
        e = e + 0.5 * kappa * (x * apply_laplacian(k.float(), x)).sum(-1)
    return e


def stability_report(x: torch.Tensor, v: torch.Tensor, a: torch.Tensor | None = None) -> dict[str, float]:
    report = {
        "x_norm_max": x.norm(dim=-1).max().item(),
        "v_norm_max": v.norm(dim=-1).max().item(),
        "nonfinite_count": float((~torch.isfinite(x)).sum() + (~torch.isfinite(v)).sum()),
    }
    if a is not None:
        report["a_norm_max"] = a.norm(dim=-1).max().item()
    return report
