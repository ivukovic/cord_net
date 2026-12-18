"""Experiment B4 diagnostic: linear probe of the queried value on saved associative-recall checkpoints.

The model reads a sequence up to and including the query. A multinomial logistic regression predicts the
queried value from the final state:
    m        [x_hat, v_hat] ("osc")        [m, x_hat, v_hat] ("all")
For the GRU-transport control, [x, v] is the GRU hidden state, normalized the same way.
One probe per feature set is fitted on in-dist P1, P2, P4, P8 at G10 together (train / val splits) and
tested on each test cell with disjoint data. Compared with model accuracy it shows whether the final
state holds an answer the trained readout does not use. Linear unreadability does not prove absence.

Usage:
    python experiments/assoc_probe.py --runs outputs/expB_assoc_b4_A_seed* --out outputs/expB_assoc_probe_b4_A.json
"""

from __future__ import annotations

import argparse
import dataclasses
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
from chordnet.training import set_seed  # noqa: E402
from delayed_recall import build_model  # noqa: E402
from linear_probe import probe  # noqa: E402

FIT_CELLS = ((1, 10, False), (2, 10, False), (4, 10, False), (8, 10, False))  # (pairs, gap, held_out)
TEST_CELLS = FIT_CELLS + ((16, 10, False), (8, 50, False), (2, 10, True), (4, 10, True))
SPLITS = {"train": (80_000, 8), "val": (90_000, 2), "test": (95_000, 4)}  # seed, batches of 256
FEATURES = {"m": ("m",), "osc": ("x_hat", "v_hat"), "all": ("m", "x_hat", "v_hat")}


def cell_name(cell) -> str:
    pairs, gap, held = cell
    return f"{'held_out' if held else 'in_dist'}/p{pairs}/g{gap}"


@torch.no_grad()
def collect(model, task, cell, seed, batches):
    pairs, gap, held = cell
    gen = torch.Generator().manual_seed(seed + 1000 * pairs + gap + (500_000 if held else 0))
    eps = model.normalizer.eps
    feats = {"m": [], "x_hat": [], "v_hat": []}
    labels, correct = [], 0
    for _ in range(batches):
        tokens, targets = task.batch(256, pairs, gap, gen, held_out_query=held)
        logits, s = model.forward_chunk(tokens, model.initial_state(256))
        correct += (logits[:, -1].argmax(-1) == targets).sum().item()
        feats["m"].append(s.m)
        feats["x_hat"].append(s.x / torch.sqrt(eps + s.x_ema))
        feats["v_hat"].append(s.v / torch.sqrt(eps + s.v_ema))
        labels.append(targets)
    return {k: torch.cat(v) for k, v in feats.items()}, torch.cat(labels), correct / (256 * batches)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    rows = []
    for run in sorted({d for pat in args.runs for d in glob.glob(pat)}):
        run = Path(run)
        cfg = config_from_dict(json.loads((run / "config.json").read_text()))
        kind = json.loads((run / "metadata.json").read_text())["model"]
        task = AssociativeRecallTask(cfg.task)
        for ckpt in sorted(run.glob("*_seed*.pt")):
            seed, mode = int(ckpt.stem.split("seed")[-1]), ckpt.stem.split("_")[-2]
            model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=mode))
            set_seed(seed)
            model, _ = build_model(model_cfg, kind)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()
            fit = {sp: [collect(model, task, c, s0, nb) for c in FIT_CELLS] for sp, (s0, nb) in SPLITS.items()
                   if sp != "test"}
            pooled = {sp: ({f: torch.cat([d[0][f] for d in ds]) for f in ds[0][0]}, torch.cat([d[1] for d in ds]))
                      for sp, ds in fit.items()}
            row = {"run": run.name, "model": kind, "mode": mode, "seed": seed}
            for c in TEST_CELLS:
                feats, labels, model_acc = collect(model, task, c, *SPLITS["test"])
                row[f"{cell_name(c)}/model_acc"] = model_acc
                for fname, names in FEATURES.items():
                    row[f"{cell_name(c)}/{fname}"] = probe({**pooled, "test": (feats, labels)}, names,
                                                           cfg.model.vocab_size)["test_accuracy"]
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
