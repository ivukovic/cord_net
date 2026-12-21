"""Inference-time ablation of memory gates at chosen token types, no training (spec B18).

--ablate gap_write : write gate = 0 at gap tokens (positions 3P .. 3P+G-1)
--ablate sep_erase : erase gate = 0 at the SEP of every pair (positions 3p+2)
Then the B12 probe protocol (experiments/probe_writer.py) runs on the modified model. Every
sequence in that protocol has the same length T = 3P + G + 3, and the gates run once per token, so
the token position is the call count modulo T.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_writer import probe_run  # noqa: E402


class PositionMasked(nn.Module):
    """Wraps a gate Linear; at masked positions its logits become -inf, so sigmoid gives 0."""

    def __init__(self, inner: nn.Linear, positions: set[int], seq_len: int):
        super().__init__()
        self.inner, self.positions, self.seq_len, self.calls = inner, positions, seq_len, 0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.inner(z)
        t = self.calls % self.seq_len
        self.calls += 1
        return torch.full_like(out, float("-inf")) if t in self.positions else out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--ablate", required=True, choices=("gap_write", "sep_erase"))
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--gap", type=int, default=10)
    p.add_argument("--n-train", type=int, default=4096)
    p.add_argument("--n-test", type=int, default=2048)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    P, G = args.pairs, args.gap
    T = 3 * P + G + 3

    def modify(model):
        mem = model.memory
        if args.ablate == "gap_write":
            mem.write_gate = PositionMasked(mem.write_gate, set(range(3 * P, 3 * P + G)), T)
        else:
            mem.erase_gate = PositionMasked(mem.erase_gate, {3 * q + 2 for q in range(P)}, T)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for d in sorted(glob.glob(args.runs)):
        r = probe_run(Path(d), args, modify=modify)
        print(json.dumps(r), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
