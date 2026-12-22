"""Why does a trace-memory model lose accuracy at a gap beyond the trained one? No training (spec CNRM-4).

On the stored checkpoints of a two-GRU model with TraceMemory (CNRM-2), associative recall, P pairs:
  1. accuracy at the trained gap and at the long gap, intact, and with the memory's write gate set to
     0 at the gap tokens (and, separately, also at the QUERY and query-key tokens): if accuracy comes
     back, the writes during the gap are the cause;
  2. the mean write gate at SEP, key/value and gap tokens;
  3. drift of the reader: the same pairs and query are run with the trained gap and with the long gap
     (extra distractors appended to the gap); the read code of the ANSWER token is compared between
     the two (resonant: mean cos of the phase difference per resonator, 1 = same phases, 0 =
     unrelated; product: cosine of the two read codes).
Intact accuracy at the long gap uses the B22 sequences and must equal the stored CNRM-2 value.

Usage:
    python experiments/trace_gap_diag.py --runs "outputs/expB_assoc_c2_G2R512_seed*" --arm G2R512 \
        --out outputs/c4/G2R512.jsonl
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
from gate_ablation import PositionMasked  # noqa: E402
from probe_writer import load_run  # noqa: E402


@torch.no_grad()
def accuracy(model, task, pairs, gap, off, batches, bs, seed) -> float:
    """off: token positions at which the write gate is forced to 0."""
    inner = model.memory.token_gate
    if off:
        model.memory.token_gate = PositionMasked(inner, set(off), task.seq_len(pairs, gap))
    gen = torch.Generator().manual_seed(seed + 1000 * pairs + gap)  # as assoc_recall.evaluate
    correct = 0
    for _ in range(batches):
        tokens, targets = task.batch(bs, pairs, gap, gen)
        logits, _ = model.forward_chunk(tokens, model.initial_state(bs))
        correct += (logits[:, -1].float().argmax(-1) == targets).sum().item()
    model.memory.token_gate = inner
    return correct / (batches * bs)


@torch.no_grad()
def gates_and_drift(model, task, pairs, gap, long_gap, bs, seed) -> dict:
    gen = torch.Generator().manual_seed(seed + 7)
    tokens, _ = task.batch(bs, pairs, gap, gen)
    lo = task.cfg.num_keys + task.cfg.num_values
    extra = torch.randint(lo, lo + task.cfg.num_distractors, (bs, long_gap - gap), generator=gen)
    cut = 3 * pairs + gap
    long_tokens = torch.cat([tokens[:, :cut], extra, tokens[:, cut:]], dim=1)  # same pairs and query, longer gap
    codes = {}
    for name, toks in (("short", tokens), ("long", long_tokens)):
        seen, trace = [], {}
        handle = model.memory.read_code.register_forward_hook(lambda mod, inp, out: seen.append(out) and None)
        model.forward_chunk(toks, model.initial_state(bs), trace)
        handle.remove()
        codes[name] = seen[-1]  # the read code of the ANSWER token
        if name == "long":
            g = torch.stack(trace["write"])  # mean write gate per token
            sep = [3 * p + 2 for p in range(pairs)]
            kv = [3 * p + q for p in range(pairs) for q in (0, 1)]
            out = {"gate/sep": g[sep].mean().item(), "gate/kv": g[kv].mean().item(),
                   "gate/gap": g[3 * pairs:3 * pairs + long_gap].mean().item(),
                   "gate/gap_sum": g[3 * pairs:3 * pairs + long_gap].sum().item(), "gate/sep_sum": g[sep].sum().item()}
    if model.memory.kind == "resonant":
        out["read_code_agreement"] = torch.cos(codes["short"] - codes["long"]).mean().item()
    else:
        out["read_code_agreement"] = torch.nn.functional.cosine_similarity(codes["short"], codes["long"], dim=-1).mean().item()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--gap", type=int, default=10)
    p.add_argument("--long-gap", type=int, default=50)
    p.add_argument("--batches", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    P = args.pairs
    with out.open("w") as f:
        for d in sorted(glob.glob(args.runs)):
            if not list(Path(d).glob("*.pt")):
                continue
            model, cfg, rec, _ = load_run(Path(d))
            task = AssociativeRecallTask(cfg.task)
            bs, seed = cfg.train.batch_size, EVAL_SEED + rec["seed"]
            r = {"arm": args.arm, "seed": rec["seed"]}
            for g in (args.gap, args.long_gap):
                gap_tokens = list(range(3 * P, 3 * P + g))
                tail = [3 * P + g, 3 * P + g + 1]  # QUERY and the query key; the ANSWER token is read before its write
                r[f"g{g}/intact"] = accuracy(model, task, P, g, [], args.batches, bs, seed)
                r[f"g{g}/gap_off"] = accuracy(model, task, P, g, gap_tokens, args.batches, bs, seed)
                r[f"g{g}/gap_tail_off"] = accuracy(model, task, P, g, gap_tokens + tail, args.batches, bs, seed)
            r.update(gates_and_drift(model, task, P, args.gap, args.long_gap, bs, seed))
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
