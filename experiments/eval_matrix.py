"""Model accuracy of trained checkpoints on a matrix of evaluation conditions, no training (spec B22).

For each run directory: rebuild the model, check that the stored P8/G10 accuracy is reproduced on
the stored evaluation batches, then evaluate every cell on fresh sequences (their own seeds, more
examples than the training script's final evaluation). One factor changes per cell against the
in-distribution reference P8/G10.

Usage:
    python experiments/eval_matrix.py --runs "outputs/expB_assoc_b21_WK0B_seed*" --arm WK0B \
        --out outputs/b22/WK0B.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from assoc_recall import evaluate  # noqa: E402
from chordnet.data import AssociativeRecallTask  # noqa: E402
from probe_writer import load_run  # noqa: E402

# (split, pairs, gap); training uses 1-8 pairs, gap 0-10, and no held-out key-value combination
CELLS = (("in_dist", 8, 10),    # reference
         ("in_dist", 16, 10),   # more pairs than trained
         ("in_dist", 8, 50),    # longer gap than trained
         ("held_out", 8, 10),   # queried pair is an unseen key-value combination
         ("held_out", 2, 10))
EVAL_SEED = 2_000_000  # fresh sequences: the training script's final evaluation uses 10_000 + seed


def run(d: Path, arm: str, batches: int) -> dict:
    model, cfg, rec, _ = load_run(d)
    task = AssociativeRecallTask(cfg.task)
    seed, bs, cpu = rec["seed"], cfg.train.batch_size, torch.device("cpu")
    out = {"arm": arm, "seed": seed, "examples": batches * bs,
           "stored_acc": rec["final_eval"]["in_dist/p8/g10"]["accuracy"],
           "check_acc": evaluate(model, task, 8, 10, False, cfg.train.eval_batches, bs, 10_000 + seed,
                                 cpu, "fp32")["accuracy"]}
    for split, pairs, gap in CELLS:
        out[f"{split}/p{pairs}/g{gap}"] = evaluate(model, task, pairs, gap, split == "held_out", batches, bs,
                                                   EVAL_SEED + seed, cpu, "fp32")["accuracy"]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batches", type=int, default=64, help="evaluation batches per cell (x train.batch_size)")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for d in sorted(glob.glob(args.runs)):
            if not list(Path(d).glob("*.pt")):  # a run that failed in training saved no checkpoint
                continue
            r = run(Path(d), args.arm, args.batches)
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
