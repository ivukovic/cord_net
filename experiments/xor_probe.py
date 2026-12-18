"""Experiment B2 follow-up: linear probes on the final state of saved XOR checkpoints (no training of the model).

For each checkpoint and (g1, g2, g3) cell, the model runs (no gradients) on fresh sequences up to and
including ANSWER; logistic regressions predict bit a, bit b and a xor b from the final state:
    m        [x_hat, v_hat] ("osc")        [m, x_hat, v_hat] ("all")
For the GRU-transport control, [x, v] is the GRU hidden state, normalized the same way.
Probes are fitted per cell (is the information still in the state?), for transfer, fitted on
the shortest cell and tested on each cell (does the representation drift?), and pooled, fitted on
all cells together and tested on each (is there one readout that works at every length?). Splits use generators
disjoint from training and evaluation seeds. Linear unreadability does not prove absence of information.

Usage:
    python experiments/xor_probe.py --runs "outputs/expB2_xor_chordnet_*_tri_*" --out outputs/expB2_xor_probe.json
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
from chordnet.data import TemporalXorTask  # noqa: E402
from chordnet.training import set_seed  # noqa: E402
from delayed_recall import build_model  # noqa: E402
from linear_probe import probe  # noqa: E402

CELLS = ((0, 32, 0), (32, 32, 32), (64, 32, 64), (96, 32, 96))
SPLITS = {"train": (80_000, 8), "val": (90_000, 2), "test": (95_000, 4)}  # seed, batches of 256
FEATURES = {"m": ("m",), "osc": ("x_hat", "v_hat"), "all": ("m", "x_hat", "v_hat")}


@torch.no_grad()
def collect(model, task, cell, seed, batches):
    g1, g2, _ = cell
    gen = torch.Generator().manual_seed(seed + 10_000 * cell[0] + 100 * cell[1] + cell[2])
    eps = model.normalizer.eps
    feats = {"m": [], "x_hat": [], "v_hat": []}
    labels = {"a": [], "b": [], "xor": []}
    correct = 0
    for _ in range(batches):
        tokens, targets = task.batch(256, cell, gen)
        logits, s = model.forward_chunk(tokens, model.initial_state(256))
        correct += (logits[:, -1].argmax(-1) == targets).sum().item()
        feats["m"].append(s.m)
        feats["x_hat"].append(s.x / torch.sqrt(eps + s.x_ema))
        feats["v_hat"].append(s.v / torch.sqrt(eps + s.v_ema))
        labels["a"].append(tokens[:, g1])
        labels["b"].append(tokens[:, g1 + 1 + g2])
        labels["xor"].append(targets)
    return ({k: torch.cat(v) for k, v in feats.items()}, {k: torch.cat(v) for k, v in labels.items()},
            correct / (256 * batches))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    rows = []
    for run in sorted({d for pat in args.runs for d in glob.glob(pat)}):
        run = Path(run)
        cfg = config_from_dict(json.loads((run / "config.json").read_text()))
        kind = json.loads((run / "metadata.json").read_text())["model"]
        task = TemporalXorTask(cfg.task)
        for ckpt in sorted(run.glob("*_seed*.pt")):
            seed = int(ckpt.stem.split("seed")[-1])
            model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=ckpt.stem.split("_")[-2]))
            set_seed(seed)
            model, _ = build_model(model_cfg, kind)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.eval()
            data = {c: {sp: collect(model, task, c, s0, nb) for sp, (s0, nb) in SPLITS.items()} for c in CELLS}
            row = {"run": run.name, "model": kind, "seed": seed}
            for c in CELLS:
                name = "g" + "-".join(map(str, c))
                row[f"{name}/model_acc"] = data[c]["test"][2]
                for target in ("a", "b", "xor"):
                    splits = {sp: (d[0], d[1][target]) for sp, d in data[c].items()}
                    ref = {sp: (d[0], d[1][target]) for sp, d in data[CELLS[0]].items()}
                    pooled = {sp: ({f: torch.cat([data[cc][sp][0][f] for cc in CELLS]) for f in data[c][sp][0]},
                                   torch.cat([data[cc][sp][1][target] for cc in CELLS])) for sp in ("train", "val")}
                    for fname, names in FEATURES.items():
                        row[f"{name}/{target}/{fname}"] = probe(splits, names, 2)["test_accuracy"]
                        row[f"{name}/{target}/{fname}/transfer"] = probe(ref, names, 2, splits)["test_accuracy"]
                        # one probe fitted on all cells together (train/val splits), tested on this cell's test split
                        row[f"{name}/{target}/{fname}/pooled"] = probe({**pooled, "test": splits["test"]}, names, 2)["test_accuracy"]
            rows.append(row)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                              if "transfer" not in k and ("model_acc" in k or "/all" in k or not k.startswith("g"))}),
                  flush=True)
            Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
