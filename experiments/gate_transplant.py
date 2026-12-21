"""Transplant of trained parameters between checkpoints, no training (specs B15, B16).

Loads each recipient run, replaces one part by a donor run's (--part gates: memory.write_gate.* and
memory.erase_gate.*, B15; --part writer_proj: the writer projection pair_features.proj.*, B16), then
runs the B12 probe protocol (experiments/probe_writer.py) on the patched model.

Donor of seed s: the run of --donor-runs with seed s (--donor-shift 0), or with seed
(s + shift) mod 15 (--donor-shift k: same arm, other seed; the basis-mismatch control).

Usage:
    python experiments/gate_transplant.py --runs "outputs/expB_assoc_b13_G2B_seed*" \
        --donor-runs "outputs/expB_assoc_b6_G2_seed*" --arm G2B_from_G2 --out outputs/b15/G2B_from_G2.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_writer import probe_run  # noqa: E402

PARTS = {"gates": ("memory.write_gate.", "memory.erase_gate."),  # spec B15
         "writer_proj": ("pair_features.proj.",)}  # the writer's projection W in gru_gru (spec B16)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--donor-runs", required=True)
    p.add_argument("--donor-shift", type=int, default=0)
    p.add_argument("--part", default="gates", choices=tuple(PARTS))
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
    donors = {int(re.search(r"_seed(\d+)_", Path(d).name).group(1)): Path(d) for d in glob.glob(args.donor_runs)}

    def patch(state, seed):
        donor_dir = donors[(seed + args.donor_shift) % len(donors)]
        donor = torch.load(next(donor_dir.glob("*.pt")), map_location="cpu")
        keys = [k for k in state if k.startswith(PARTS[args.part])]
        assert len(keys) == 2 * len(PARTS[args.part]), keys  # weight and bias of each module
        for k in keys:
            state[k] = donor[k].clone()
        return state

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for d in sorted(glob.glob(args.runs)):
        r = probe_run(Path(d), args, patch=patch)
        print(json.dumps(r), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
