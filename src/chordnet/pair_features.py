"""Pair-feature map from normalized oscillator states (spec §5; formerly `chord`, renamed per B13)."""

from __future__ import annotations

import torch
from torch import nn

from chordnet.config import PairFeaturesConfig

# Dense projection from O(N^2) pair features is a reference implementation only (spec §5.2).
DENSE_PROJECTION_MAX_STRINGS = 255


def pair_feature_dim(num_strings: int, features: str) -> int:
    pairs = num_strings * (num_strings - 1) // 2
    per_mode = {"full": 2 * pairs, "full_half": 2 * ((pairs + 1) // 2), "amplitude": pairs, "phase": pairs, "none": 0}
    return 2 * num_strings + per_mode[features]


class PairFeatures(nn.Module):
    """c_t = W [x_hat, v_hat, A, P] with A_ij = x_i x_j and P_ij = x_i v_j - x_j v_i for i < j only.

    features selects the ablation: full (A and P), amplitude (A), phase (P), none; full_half keeps A and
    P on every other pair i < j, so its projection has the size of amplitude or phase (spec B11).
    """

    def __init__(self, num_strings: int, cfg: PairFeaturesConfig):
        super().__init__()
        if num_strings > DENSE_PROJECTION_MAX_STRINGS:
            raise NotImplementedError(
                "N >= 256 requires a scalable pair-feature projection (spec §5.2); planned for the scaling phase"
            )
        self.features = cfg.features
        i, j = torch.triu_indices(num_strings, num_strings, offset=1)
        if cfg.features == "full_half":
            i, j = i[::2], j[::2]
        self.register_buffer("idx_i", i, persistent=False)
        self.register_buffer("idx_j", j, persistent=False)
        self.feature_dim = pair_feature_dim(num_strings, cfg.features)
        self.proj = nn.Linear(self.feature_dim, cfg.dim)

    def pair_features(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        xi, xj = x[:, self.idx_i], x[:, self.idx_j]
        parts = [x, v]
        if self.features in ("full", "full_half", "amplitude"):
            parts.append(xi * xj)
        if self.features in ("full", "full_half", "phase"):
            parts.append(xi * v[:, self.idx_j] - xj * v[:, self.idx_i])
        return torch.cat(parts, dim=-1)

    def forward(self, x_hat: torch.Tensor, v_hat: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pair_features(x_hat, v_hat))
