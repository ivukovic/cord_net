"""Evaluate saved Experiment B2 checkpoints on extra (g1, g2, g3) cells without retraining (spec §12.4).

Usage:
    python experiments/xor_eval_ckpt.py --runs outputs/expB2_xor_chordnet_calglobal_tri_a_* ... \
        --triples 0,32,0 16,32,16 --out outputs/expB2_xor_lengths.json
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
from xor_recall import evaluate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run directories (globs allowed)")
    p.add_argument("--triples", nargs="+", required=True, help="g1,g2,g3")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    triples = [tuple(int(x) for x in t.split(",")) for t in args.triples]
    torch.set_num_threads(16)
    rows = []
    for run in sorted({d for pat in args.runs for d in glob.glob(pat)}):
        run = Path(run)
        cfg = config_from_dict(json.loads((run / "config.json").read_text()))
        meta = json.loads((run / "metadata.json").read_text())
        task = TemporalXorTask(cfg.task)
        for ckpt in sorted(run.glob("*_seed*.pt")):
            kind, mode, seed = meta["model"], ckpt.stem.split("_")[-2], int(ckpt.stem.split("seed")[-1])
            model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=mode))
            set_seed(seed)
            model, _ = build_model(model_cfg, kind)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            res = {"run": run.name, "model": kind, "seed": seed}
            for t in triples:
                res["g" + "-".join(map(str, t))] = evaluate(model, task, t, cfg.train.eval_batches, cfg.train.batch_size,
                                                            10_000 + seed, torch.device("cpu"), "fp32")["accuracy"]
            rows.append(res)
            print(json.dumps(res), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
