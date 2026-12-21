"""Norm of c_write and memory write-path gate statistics per token type, no training (spec B17).

For each checkpoint, on fresh P8/G10 sequences: mean ||c_write||, write gate sigmoid(W_w z),
erase gate, |candidate| = |tanh(W_m z)|, and the saturated fraction of the write gate (> 0.9),
separately at SEP, at key/value tokens and at gap tokens.

Usage:
    python experiments/diag_write_gates.py --runs "outputs/expB_assoc_b6_G2_seed*" --arm G2 --out outputs/b17/G2.jsonl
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

from chordnet.config import config_from_dict  # noqa: E402
from chordnet.data import AssociativeRecallTask  # noqa: E402
from chordnet.training import autocast_context, set_seed  # noqa: E402
from delayed_recall import build_model  # noqa: E402
from probe_writer import sequences  # noqa: E402


@torch.no_grad()
def run(d: Path, n: int, P: int, G: int) -> dict:
    cfg = config_from_dict(json.loads((d / "config.json").read_text()))
    res = json.loads((d / "results.json").read_text())
    rec = res[0] if isinstance(res, list) else res
    build_model(cfg.model, rec["model"])
    set_seed(rec["seed"])
    model, _ = build_model(cfg.model, rec["model"])
    model.load_state_dict(torch.load(next(d.glob("*.pt")), map_location="cpu"))
    model.eval()
    task = AssociativeRecallTask(cfg.task)
    toks, _ = sequences(task, n, cfg.train.batch_size, P, G, 555_000 + rec["seed"])
    zs = []
    # the write-path gates read z = [c_write ; m_t] (SelectiveMemory.forward)
    h = model.memory.register_forward_hook(
        lambda mod, inp, out: zs.append(torch.cat([inp[0].float(), inp[1]], dim=-1)) and None)
    for b in range(0, n, cfg.train.batch_size):
        with autocast_context(cfg.train.precision, toks.device):
            model.forward_chunk(toks[b:b + cfg.train.batch_size], model.initial_state(cfg.train.batch_size))
    h.remove()
    T = toks.shape[1]
    # hooks fire once per token per batch: (chunks * T, B, D) -> (n, T, D)
    z = torch.stack(zs).reshape(n // cfg.train.batch_size, T, cfg.train.batch_size, -1)
    z = z.permute(0, 2, 1, 3).reshape(n, T, -1)
    mem = model.memory
    cw = cfg.model.pair_features.dim
    w = torch.sigmoid(mem.write_gate(z))
    e = torch.sigmoid(mem.erase_gate(z))
    c = torch.tanh(mem.candidate(z)).abs()
    pos = {"sep": [3 * p + 2 for p in range(P)], "kv": [3 * p + q for p in range(P) for q in (0, 1)],
           "gap": list(range(3 * P, 3 * P + G))}
    out = {"run": d.name, "seed": rec["seed"]}
    for name, idx in pos.items():
        out[f"norm/{name}"] = z[:, idx, :cw].norm(dim=-1).mean().item()  # ||c_write||
        out[f"write/{name}"] = w[:, idx].mean().item()
        out[f"write_sat/{name}"] = (w[:, idx] > 0.9).float().mean().item()
        out[f"erase/{name}"] = e[:, idx].mean().item()
        out[f"cand/{name}"] = c[:, idx].mean().item()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for d in sorted(glob.glob(args.runs)):
            r = {"arm": args.arm, **run(Path(d), args.n, 8, 10)}
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
