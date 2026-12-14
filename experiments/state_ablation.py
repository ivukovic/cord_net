"""Phase 2d: state-ablation controls at the query (spec §14 Phase 2d).

For each saved checkpoint the same evaluation sequences are run up to (not including)
the QUERY token; the carried state is then intervened on and only the QUERY token is
processed. Chunked forward is exact (tests/test_model.py), so `none` equals the plain
evaluation. Interventions:

    none              no change (reference)
    sham              same tensors cloned (checks the intervention path itself)
    reset_m           m = 0; oscillator state kept
    reset_xv          x = v = 0; x_ema, v_ema, gate state kept (physical state only)
    reset_osc_clean   x = v = 0, x_ema = v_ema = 1, gate_ready = False; m kept
    reset_all         every row reset as a new document (reset_state)

Per example: norms of x, v, m after the key, before the query; read gate at the query;
split by success under `none`. No training.

Usage:
    python experiments/state_ablation.py --run-dir outputs/phase2_marked_recall_phase2d_ckpt_...
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chordnet import ChordNet  # noqa: E402
from chordnet.config import config_from_dict  # noqa: E402
from chordnet.data import DelayedRecallTask  # noqa: E402
from chordnet.state import State, reset_state  # noqa: E402
from chordnet.training import JsonlLogger, make_run_dir, run_metadata  # noqa: E402

INTERVENTIONS = ("none", "sham", "reset_m", "reset_xv", "reset_osc_clean", "reset_all")


def intervene(state: State, kind: str) -> State:
    b = state.x.shape[0]
    every = torch.ones(b, dtype=torch.bool, device=state.x.device)
    if kind == "none":
        return state
    if kind == "sham":
        return State(**{k: v.clone() for k, v in state.tensors().items()})
    if kind == "reset_m":
        return dataclasses.replace(state, m=torch.zeros_like(state.m))
    if kind == "reset_xv":
        return dataclasses.replace(state, x=torch.zeros_like(state.x), v=torch.zeros_like(state.v))
    if kind == "reset_osc_clean":
        return dataclasses.replace(reset_state(state, every), m=state.m)
    if kind == "reset_all":
        return reset_state(state, every)
    raise ValueError(kind)


def rms(t: torch.Tensor) -> torch.Tensor:
    return t.pow(2).mean(-1).sqrt()


@torch.no_grad()
def ablate(model: ChordNet, task: DelayedRecallTask, delay: int, batches: int, batch_size: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed + delay)  # same sequences as delayed_recall.evaluate
    correct = {k: 0 for k in INTERVENTIONS}
    total = 0
    rows = []
    for _ in range(batches):
        tokens, targets = task.batch(batch_size, delay, gen)
        s_key = model.forward_chunk(tokens[:, :2], model.initial_state(batch_size))[1]
        s_pre = model.forward_chunk(tokens[:, 2:-1], s_key)[1]
        preds = {}
        for kind in INTERVENTIONS:
            trace: dict = {}
            logits, _ = model.forward_chunk(tokens[:, -1:], intervene(s_pre, kind), trace if kind == "none" else None)
            preds[kind] = logits[:, -1].argmax(-1)
            correct[kind] += (preds[kind] == targets).sum().item()
            if kind == "none":
                read_gate = trace["read_rows"][0] if "read_rows" in trace else torch.full((batch_size,), float("nan"))
        ok = preds["none"] == targets
        for i in range(batch_size):
            rows.append({
                "ok": bool(ok[i]),
                "x_key": rms(s_key.x[i]).item(), "v_key": rms(s_key.v[i]).item(), "m_key": rms(s_key.m[i]).item(),
                "x_pre": rms(s_pre.x[i]).item(), "v_pre": rms(s_pre.v[i]).item(), "m_pre": rms(s_pre.m[i]).item(),
                "m_max_pre": s_pre.m[i].abs().max().item(), "read_gate": read_gate[i].item(),
            })
        total += batch_size
    acc = {k: correct[k] / total for k in INTERVENTIONS}
    split = {}
    for label, sel in (("ok", True), ("fail", False)):
        sub = [r for r in rows if r["ok"] == sel]
        split[label] = {"n": len(sub), **{k: statistics.fmean(r[k] for r in sub) for k in rows[0] if k != "ok"}} if sub else {"n": 0}
    return {"delay": delay, "accuracy": acc, "by_outcome": split}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--batches", type=int, default=None, help="default: train.eval_batches")
    args = p.parse_args()
    src = Path(args.run_dir)
    ckpts = sorted((src / "checkpoints").glob("*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {src / 'checkpoints'}")
    out = make_run_dir(ROOT / "outputs", "phase2d_state_ablation")
    torch.set_grad_enabled(False)
    meta = run_metadata(torch.device("cpu"), "fp32", None)
    meta.update(argv=sys.argv, source_run=str(src))
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger = JsonlLogger(out / "metrics.jsonl")
    results = []
    for path in ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = config_from_dict(ck["config"])
        model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=ck["mode"]))
        model = ChordNet(model_cfg)
        model.load_state_dict(ck["model"])
        model.eval()
        task = DelayedRecallTask(dataclasses.replace(cfg.task, num_interfering=ck["interfering"]))
        batches = args.batches or cfg.train.eval_batches
        for delay in cfg.task.eval_delays:
            r = ablate(model, task, delay, batches, cfg.train.batch_size, 10_000 + ck["seed"])
            r.update(mode=ck["mode"], interfering=ck["interfering"], seed=ck["seed"])
            logger.log(r)
            results.append(r)
            print(json.dumps({k: r[k] for k in ("interfering", "seed", "delay", "accuracy")}), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))

    lines = ["| interfering | delay | " + " | ".join(INTERVENTIONS) + " |", "|" + "---|" * (2 + len(INTERVENTIONS))]
    for i in sorted({r["interfering"] for r in results}):
        for d in sorted({r["delay"] for r in results}):
            sub = [r for r in results if r["interfering"] == i and r["delay"] == d]
            cells = []
            for k in INTERVENTIONS:
                vals = [r["accuracy"][k] for r in sub]
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                cells.append(f"{statistics.fmean(vals):.3f} +- {sd:.3f}")
            lines.append(f"| {i} | {d} | " + " | ".join(cells) + " |")
    lines.append(f"\nMean +- SD over {len({r['seed'] for r in results})} seeds. Chance 1/S.")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
