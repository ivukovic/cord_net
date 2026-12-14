"""Decoder: h_t = LayerNorm(W_c c_t + W_read read_t), logits = W_o h_t (spec §6.3)."""

from __future__ import annotations

import torch
from torch import nn


class Decoder(nn.Module):
    def __init__(self, rep_dim: int, memory_dim: int | None, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.from_chord = nn.Linear(rep_dim, hidden_dim)
        # None when memory is not read: the read path is removed, not zeroed.
        self.from_memory = nn.Linear(memory_dim, hidden_dim, bias=False) if memory_dim else None
        self.norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def hidden(self, c: torch.Tensor, read: torch.Tensor | None) -> torch.Tensor:
        h = self.from_chord(c)
        if self.from_memory is not None:
            h = h + self.from_memory(read)
        return self.norm(h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.out(h)
