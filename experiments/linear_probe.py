"""Phase 2d follow-up: linear probes on the state before the QUERY token.

For each saved checkpoint and delay, the model is run (no gradients) on fresh
sequences up to, not including, QUERY. A multinomial logistic regression is fitted
to predict the marked key from:

    P1 m        P2 x_hat        P3 v_hat        P4 [m, x_hat, v_hat]        P5 [x_hat, v_hat]

x_hat = x / sqrt(eps + x_ema) (likewise v_hat), as the model itself normalizes.
Train / validation / test sequences come from separate generators (seeds disjoint from
training and from the Phase 2 evaluation seeds). Features are standardized with
training statistics; the L2 strength is selected on validation; test accuracy is reported.
Linear unreadability does not prove absence of information (it may be nonlinear).

Usage:
    python experiments/linear_probe.py --run-dir outputs/phase2_marked_recall_phase2d_ckpt_...
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chordnet import ChordNet  # noqa: E402
from chordnet.config import config_from_dict  # noqa: E402
from chordnet.data import DelayedRecallTask  # noqa: E402
from chordnet.training import JsonlLogger, make_run_dir, run_metadata  # noqa: E402

PROBES = {"m": ("m",), "x_hat": ("x_hat",), "v_hat": ("v_hat",),
          "all": ("m", "x_hat", "v_hat"), "osc": ("x_hat", "v_hat")}
L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1)
SPLIT_SEEDS = {"train": 50_000, "val": 60_000, "test": 70_000}


@torch.no_grad()
def collect(model, task, delay, n_batches, batch_size, seed) -> tuple[dict, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed + delay)
    feats = {"m": [], "x_hat": [], "v_hat": []}
    keys = []
    eps = model.normalizer.eps
    for _ in range(n_batches):
        tokens, targets = task.batch(batch_size, delay, gen)
        _, s = model.forward_chunk(tokens[:, :-1], model.initial_state(batch_size))
        feats["m"].append(s.m)
        feats["x_hat"].append(s.x / torch.sqrt(eps + s.x_ema))
        feats["v_hat"].append(s.v / torch.sqrt(eps + s.v_ema))
        keys.append(targets)
    return {k: torch.cat(v) for k, v in feats.items()}, torch.cat(keys)


def fit_logreg(x, y, classes, l2, steps=200):
    w = torch.zeros(x.shape[1], classes, requires_grad=True)
    b = torch.zeros(classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + l2 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def probe(splits: dict, names: tuple, classes: int, test_split: dict | None = None) -> dict:
    """Fit on splits["train"], select L2 on splits["val"], test on splits["test"] or on test_split."""

    def build(split, source=None):
        source = source or splits
        return torch.cat([source[split][0][n] for n in names], dim=-1)

    xtr, xva = build("train"), build("val")
    xte = build("test", test_split)
    mu, sd = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    xtr, xva, xte = (xtr - mu) / sd, (xva - mu) / sd, (xte - mu) / sd
    ytr, yva = splits["train"][1], splits["val"][1]
    yte = (test_split or splits)["test"][1]
    best = None
    for l2 in L2_GRID:
        with torch.enable_grad():
            w, b = fit_logreg(xtr, ytr, classes, l2)
        va = ((xva @ w + b).argmax(-1) == yva).float().mean().item()
        if best is None or va > best[0]:
            best = (va, l2, w, b)
    _, l2, w, b = best
    logits = xte @ w + b
    return {"test_accuracy": ((logits.argmax(-1) == yte).float().mean().item()),
            "test_ce": F.cross_entropy(logits, yte).item(), "l2": l2, "features": xtr.shape[1]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--delays", type=int, nargs="+", default=[100, 200, 500])
    p.add_argument("--transfer-from", type=int, default=None,
                   help="fit probes at this delay and test them at every --delays value (drift test)")
    p.add_argument("--batches", type=int, nargs=3, default=[16, 4, 8], metavar=("TRAIN", "VAL", "TEST"))
    args = p.parse_args()
    src = Path(args.run_dir)
    ckpts = sorted((src / "checkpoints").glob("*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {src / 'checkpoints'}")
    torch.set_grad_enabled(False)
    out = make_run_dir(ROOT / "outputs", "phase2d_linear_probe" + ("_transfer" if args.transfer_from else ""))
    meta = run_metadata(torch.device("cpu"), "fp32", None)
    meta.update(argv=sys.argv, source_run=str(src), split_seeds=SPLIT_SEEDS, l2_grid=L2_GRID)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger = JsonlLogger(out / "metrics.jsonl")
    results = []
    for path in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("model_kind", "chordnet") != "chordnet":
            continue
        cfg = config_from_dict(ck["config"])
        model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=ck["mode"]))
        model = ChordNet(model_cfg)
        model.load_state_dict(ck["model"])
        model.eval()
        task = DelayedRecallTask(dataclasses.replace(cfg.task, num_interfering=ck["interfering"]))
        classes = cfg.task.num_symbols
        def gather(delay):
            return {name: collect(model, task, delay, nb, cfg.train.batch_size, SPLIT_SEEDS[name] + ck["seed"])
                    for name, nb in zip(SPLIT_SEEDS, args.batches)}

        source = gather(args.transfer_from) if args.transfer_from is not None else None
        for delay in args.delays:
            splits = gather(delay)
            if source is None:
                probes = {k: probe(splits, names, classes) for k, names in PROBES.items()}
            else:
                probes = {k: probe(source, names, classes, test_split=splits) for k, names in PROBES.items()}
            r = {"interfering": ck["interfering"], "seed": ck["seed"], "delay": delay,
                 "fit_delay": args.transfer_from if source is not None else delay, "probes": probes}
            logger.log(r)
            results.append(r)
            print(json.dumps({k: r[k] for k in ("interfering", "seed", "delay")} |
                             {k: round(v["test_accuracy"], 3) for k, v in r["probes"].items()}), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    lines = ["| interfering | delay | " + " | ".join(PROBES) + " |", "|" + "---|" * (2 + len(PROBES))]
    for i in sorted({r["interfering"] for r in results}):
        for d in sorted({r["delay"] for r in results}):
            sub = [r for r in results if r["interfering"] == i and r["delay"] == d]
            cells = []
            for k in PROBES:
                vals = [r["probes"][k]["test_accuracy"] for r in sub]
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(f"{statistics.fmean(vals):.3f} +- {sd:.3f}")
            lines.append(f"| {i} | {d} | " + " | ".join(cells) + " |")
    fit = f"probes fitted at delay {args.transfer_from}" if args.transfer_from else "probes fitted per delay"
    lines.append(f"\nTest accuracy of the marked key, mean +- SD over seeds; {fit}. Chance 1/{classes}.")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
