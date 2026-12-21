"""Linear probes on the memory write path of trained two-transport models (spec B12).

For each checkpoint: run the model on fresh associative-recall sequences (in distribution, P pairs,
gap G), record per token the writer's normalized state [x_hat ; v_hat] (input of the writer's
PairFeatures), its projection c_write (output) and the memory m after the token's write, then fit
multinomial logistic-regression probes on one set of sequences and score them on another.

Probes (spec B12):
  bind_val / bind_sep : at the value token / the SEP of every pair, the pair identity
                        key * num_values + value (num_keys * num_values classes)
  recall             : at the last gap token (before QUERY), for each key j, the value stored under
                        key j, over sequences that contain key j; accuracy averaged over keys

The model's own accuracy is recomputed on the same eval batches as experiments/assoc_recall.py
(check against the stored final_eval) and on the probe test sequences.

Usage:
    python experiments/probe_writer.py --runs "outputs/expB_assoc_b78_WK0_seed*" --arm WK0 \
        --out outputs/b12_probes/WK0.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from chordnet.config import config_from_dict  # noqa: E402
from chordnet.data import AssociativeRecallTask  # noqa: E402
from chordnet.training import autocast_context, set_seed  # noqa: E402
from delayed_recall import build_model  # noqa: E402

SITES = ("state", "c_write", "m")


@torch.no_grad()
def collect(model, task, tokens, precision):
    """Per-token writer state, c_write and post-write memory: dict site -> (B, T, D)."""
    rec = {s: [] for s in SITES}
    def on_pf(mod, inp, out):  # hooks must return None, else they replace the output
        rec["state"].append(torch.cat(inp, dim=-1).float())
        rec["c_write"].append(out.float())

    def on_mem(mod, inp, out):
        rec["m"].append(out[1].float())

    h1 = model.pair_features.register_forward_hook(on_pf)
    h2 = model.memory.register_forward_hook(on_mem)
    try:
        with autocast_context(precision, tokens.device):
            logits, _ = model.forward_chunk(tokens, model.initial_state(tokens.shape[0]))
    finally:
        h1.remove()
        h2.remove()
    return {s: torch.stack(v, dim=1) for s, v in rec.items()}, logits[:, -1].float()


def sequences(task, n, batch_size, pairs, gap, seed):
    gen = torch.Generator().manual_seed(seed)
    out = [task.batch(batch_size, pairs, gap, gen) for _ in range(n // batch_size)]
    return torch.cat([t for t, _ in out]), torch.cat([y for _, y in out])


def fit_probe(x_tr, y_tr, x_te, y_te, classes, weight_decay, iters):
    """Standardized multinomial logistic regression, full-batch L-BFGS; returns test accuracy."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    x_tr, x_te = (x_tr - mu) / sd, (x_te - mu) / sd
    lin = torch.nn.Linear(x_tr.shape[1], classes)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lin(x_tr), y_tr) + weight_decay * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (lin(x_te).argmax(-1) == y_te).float().mean().item()


def load_run(run_dir: Path, patch=None):
    """Trained model of one training run directory: (model in eval mode, config, results record, checkpoint).

    The model is built after set_seed(training seed), as in training: checkpoints saved before the
    oscillator's calibrated_scale was persistent do not hold it, and it depends on the random initial
    zeta (B12 audit). patch: optional callable(state_dict, seed) -> state_dict, applied before loading.
    """
    cfg = config_from_dict(json.loads((run_dir / "config.json").read_text()))
    res = json.loads((run_dir / "results.json").read_text())
    rec = res[0] if isinstance(res, list) else res
    # the run's memory mode and baseline size are in its record, not in config.json
    model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=rec["mode"]))
    set_seed(rec["seed"])
    model, _ = build_model(model_cfg, rec["model"], rec.get("param_target"))
    ckpt = next(run_dir.glob("*.pt"))
    state = torch.load(ckpt, map_location="cpu")
    if patch is not None:
        state = patch(state, rec["seed"])
    model.load_state_dict(state)
    model.eval()
    return model, cfg, rec, ckpt


def probe_run(run_dir: Path, args, patch=None, modify=None) -> dict:
    """patch: optional callable(state_dict, seed) -> state_dict, applied before loading (spec B15).
    modify: optional callable(model), applied to the loaded model before evaluation (spec B18)."""
    model, cfg, rec, ckpt = load_run(run_dir, patch)
    model_kind, seed = rec["model"], rec["seed"]
    if modify is not None:
        modify(model)
    task = AssociativeRecallTask(cfg.task)
    precision = cfg.train.precision
    P, G, nk, nv = args.pairs, args.gap, cfg.task.num_keys, cfg.task.num_values

    # same eval batches as assoc_recall.evaluate: must reproduce the stored final accuracy
    gen = torch.Generator().manual_seed(10_000 + seed + 1000 * P + G)
    correct = total = 0
    for _ in range(cfg.train.eval_batches):
        tokens, targets = task.batch(cfg.train.batch_size, P, G, gen)
        _, last = collect(model, task, tokens, precision)
        correct += (last.argmax(-1) == targets).sum().item()
        total += len(targets)
    out = {"arm": args.arm, "seed": seed, "model": model_kind, "checkpoint": ckpt.as_posix(),
           "model_acc_eval": correct / total,
           "stored_acc_eval": rec["final_eval"][f"in_dist/p{P}/g{G}"]["accuracy"]}

    data = {}
    for split, seed_off in (("train", 1), ("test", 2)):
        toks, tgt = sequences(task, args.n_train if split == "train" else args.n_test, cfg.train.batch_size,
                              P, G, 900_000 * seed_off + seed)
        feats = {s: [] for s in SITES}
        lasts = []
        for b in range(0, len(toks), cfg.train.batch_size):
            f, last = collect(model, task, toks[b:b + cfg.train.batch_size], precision)
            for s in SITES:
                feats[s].append(f[s])
            lasts.append(last)
        data[split] = (toks, tgt, {s: torch.cat(v) for s, v in feats.items()}, torch.cat(lasts))
    toks_te, tgt_te, _, last_te = data["test"]
    out["model_acc_probe_test"] = (last_te.argmax(-1) == tgt_te).float().mean().item()

    pair_pos = torch.arange(P)
    for name, off in (("bind_val", 1), ("bind_sep", 2)):
        for s in SITES:
            xy = []
            for split in ("train", "test"):
                toks, _, feats, _ = data[split]
                keys, vals = toks[:, 3 * pair_pos], toks[:, 3 * pair_pos + 1] - nk
                x = feats[s][:, 3 * pair_pos + off].reshape(-1, feats[s].shape[-1])
                xy.append((x, (keys * nv + vals).reshape(-1)))
            out[f"{name}/{s}"] = fit_probe(*xy[0], *xy[1], nk * nv, args.weight_decay, args.iters)

    pos = 3 * P + G - 1  # last gap token: everything written, query not yet seen
    for s in SITES:
        accs = []
        for j in range(nk):
            xy = []
            for split in ("train", "test"):
                toks, _, feats, _ = data[split]
                keys = toks[:, 3 * pair_pos]
                has = (keys == j).any(1)
                val = (toks[:, 3 * pair_pos + 1] - nk)[keys == j]  # one occurrence per sequence (distinct keys)
                xy.append((feats[s][has, pos], val))
            if len(xy[0][1]) and len(xy[1][1]):
                accs.append(fit_probe(*xy[0], *xy[1], nv, args.weight_decay, args.iters))
        out[f"recall/{s}"] = sum(accs) / len(accs)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="glob of run directories")
    p.add_argument("--arm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--gap", type=int, default=10)
    p.add_argument("--n-train", type=int, default=4096)
    p.add_argument("--n-test", type=int, default=2048)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for d in sorted(glob.glob(args.runs)):
        if args.seeds is not None and not any(f"_seed{s}_" in Path(d).name for s in args.seeds):
            continue
        r = probe_run(Path(d), args)
        print(json.dumps(r), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
