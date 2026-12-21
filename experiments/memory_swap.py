"""Causal test of memory use: replace the memory the model reads when it answers, no training (spec B23).

The scored output is the logits at the last token (ANSWER). In ChordNet the memory reaches an output
only through the read of that same token (read_t = r_t * m_t feeds the decoder; no transport state
receives it), so the memory is replaced there, before the read, and nowhere else:
  intact  : normal inference
  shuffle : m_t of example i is replaced by m_t of example i - 1 of the batch (a fixed derangement)
  zero    : m_t = 0
Sequences are the B22 evaluation sequences (experiments/eval_matrix.py), so intact accuracy must
equal the B22 value. Under shuffle the script also counts how often the model answers the value that
the donor example stores under the queried key ("follows donor").

Usage:
    python experiments/memory_swap.py --runs "outputs/expB_assoc_b21_WK0B_seed*" --arm WK0B \
        --out outputs/b23/WK0B.jsonl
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

from chordnet.data import AssociativeRecallTask  # noqa: E402
from eval_matrix import EVAL_SEED  # noqa: E402
from probe_writer import load_run  # noqa: E402

CELLS = ((16, 10), (8, 50), (8, 10))  # (pairs, gap), all in distribution; (16, 10) is the primary cell
MODES = ("intact", "shuffle", "zero")


@torch.no_grad()
def run_cell(model, task, pairs: int, gap: int, batches: int, bs: int, seed: int) -> dict:
    seq_len, nk = task.seq_len(pairs, gap), task.cfg.num_keys
    out = {}
    for mode in MODES:
        calls = 0

        def swap(mod, args, kwargs):  # the memory runs once per token: position = calls mod seq_len
            nonlocal calls
            last = calls % seq_len == seq_len - 1
            calls += 1
            if mode == "intact" or not last:
                return None
            c, m, *rest = args
            return (c, m.roll(1, 0) if mode == "shuffle" else torch.zeros_like(m), *rest), kwargs

        handle = model.memory.register_forward_pre_hook(swap, with_kwargs=True)
        gen = torch.Generator().manual_seed(seed + 1000 * pairs + gap)  # as assoc_recall.evaluate
        correct = total = follows = donors = 0
        for _ in range(batches):
            tokens, targets = task.batch(bs, pairs, gap, gen)
            logits, _ = model.forward_chunk(tokens, model.initial_state(bs))
            pred = logits[:, -1].float().argmax(-1)
            correct += (pred == targets).sum().item()
            total += bs
            if mode == "shuffle":  # value the donor (example i - 1) stores under the queried key, if any
                donor = tokens.roll(1, 0)
                pos = 3 * torch.arange(pairs)
                hit = donor[:, pos] == tokens[:, -2:-1]
                has = hit.any(1)
                donor_value = (donor[:, pos + 1] * hit).sum(1)  # keys are distinct within an example
                follows += (pred == donor_value)[has].sum().item()
                donors += has.sum().item()
        handle.remove()
        out[f"p{pairs}/g{gap}/{mode}"] = correct / total
        if mode == "shuffle":
            out[f"p{pairs}/g{gap}/follows_donor"] = follows / donors
            out[f"p{pairs}/g{gap}/donor_has_key"] = donors / total
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batches", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for d in sorted(glob.glob(args.runs)):
            model, cfg, rec, _ = load_run(Path(d))
            task = AssociativeRecallTask(cfg.task)
            r = {"arm": args.arm, "seed": rec["seed"]}
            for pairs, gap in CELLS:
                r.update(run_cell(model, task, pairs, gap, args.batches, cfg.train.batch_size, EVAL_SEED + rec["seed"]))
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
