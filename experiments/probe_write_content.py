"""What the memory writes at a pair, no training (spec B19).

At the SEP of every stored pair, linear probes of the pair identity (key * num_values + value) from:
  cand  = tanh(W_m z)             candidate content
  wcand = sigmoid(W_w z) * cand   gated write (before the memory's bound)
  dm    = m_{t+1} - m_t           the actual change of the memory
with z = [c_write ; m_t]; plus the participation ratio (effective rank) of each.

Usage:
    python experiments/probe_write_content.py --runs "outputs/expB_assoc_b6_G2_seed*" --arm G2 --out outputs/b19/G2.jsonl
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
from probe_writer import fit_probe, sequences  # noqa: E402

SITES = ("cand", "wcand", "dm")


def pr(x: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(torch.cov(x.T)).clamp(min=0)
    return (ev.sum() ** 2 / (ev.pow(2).sum() + 1e-12)).item()


@torch.no_grad()
def collect(model, tokens, precision, P):
    rec = []

    def hook(mod, inp, out):
        c, m = inp[0].float(), inp[1]
        z = torch.cat([mod.write_input_gain * c, m], dim=-1)
        cand = torch.tanh(mod.candidate(z)).float()
        w = torch.sigmoid(mod.write_gate(z)).float()
        rec.append(torch.stack([cand, w * cand, out[1] - m], dim=0))

    h = model.memory.register_forward_hook(hook)
    with autocast_context(precision, tokens.device):
        model.forward_chunk(tokens, model.initial_state(tokens.shape[0]))
    h.remove()
    x = torch.stack(rec, dim=2)  # (3, B, T, D)
    sep = 3 * torch.arange(P) + 2
    return {s: x[i][:, sep] for i, s in enumerate(SITES)}  # (B, P, D)


def run(d: Path, args) -> dict:
    cfg = config_from_dict(json.loads((d / "config.json").read_text()))
    res = json.loads((d / "results.json").read_text())
    rec = res[0] if isinstance(res, list) else res
    seed = rec["seed"]
    build_model(cfg.model, rec["model"])
    set_seed(seed)
    model, _ = build_model(cfg.model, rec["model"])
    model.load_state_dict(torch.load(next(d.glob("*.pt")), map_location="cpu"))
    model.eval()
    task = AssociativeRecallTask(cfg.task)
    P, G, nk, nv, bs = args.pairs, args.gap, cfg.task.num_keys, cfg.task.num_values, cfg.train.batch_size
    data = {}
    for split, off, n in (("train", 1, args.n_train), ("test", 2, args.n_test)):
        toks, _ = sequences(task, n, bs, P, G, 900_000 * off + seed)  # the B12 probe sequences
        parts = [collect(model, toks[b:b + bs], cfg.train.precision, P) for b in range(0, n, bs)]
        feats = {s: torch.cat([q[s] for q in parts]).reshape(-1, parts[0][s].shape[-1]) for s in SITES}
        pp = torch.arange(P)
        y = (toks[:, 3 * pp] * nv + toks[:, 3 * pp + 1] - nk).reshape(-1)
        data[split] = (feats, y)
    out = {"arm": args.arm, "seed": seed}
    for s in SITES:
        out[f"bind/{s}"] = fit_probe(data["train"][0][s], data["train"][1], data["test"][0][s], data["test"][1],
                                     nk * nv, args.weight_decay, args.iters)
        out[f"pr/{s}"] = pr(data["train"][0][s])
        out[f"norm/{s}"] = data["train"][0][s].norm(dim=-1).mean().item()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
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
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for d in sorted(glob.glob(args.runs)):
            r = run(Path(d), args)
            print(json.dumps(r), flush=True)
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
