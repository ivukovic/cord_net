"""Experiment B25: which pair of four noisy sinusoid channels is in phase (spec B25).

The model reads real-valued input, four channels per step, and classifies at the last step. Training
uses one sequence length, noise level and set of frequency bands; the final evaluation has the
trained condition and three shifted cells (more noise, twice the length, unseen frequencies).

Usage:
    python experiments/phase_pairs.py --model chordnet --seeds 0
    python experiments/phase_pairs.py --model transformer --modes disabled --lr 0.001 --seeds 0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from assoc_recall import _param_groups, stability_report  # noqa: E402
from chordnet import load_config  # noqa: E402
from chordnet.data import PhasePairTask  # noqa: E402
from chordnet.training import (  # noqa: E402
    JsonlLogger,
    Timer,
    autocast_context,
    make_run_dir,
    peak_rss_bytes,
    resolve_device,
    resolve_precision,
    run_metadata,
    set_seed,
)
from delayed_recall import MODEL_KINDS, build_model  # noqa: E402


def cells(task_cfg) -> dict[str, dict]:
    """Evaluation cells: the trained condition and one shifted factor each."""
    return {"in_dist": {}, "noise": {"noise": task_cfg.eval_noise}, "length": {"seq_len": task_cfg.eval_seq_len},
            "omega": {"omega_band": task_cfg.eval_omega_band}}


@torch.no_grad()
def evaluate(model, task, shift: dict, batches, batch_size, seed, device, precision) -> dict:
    gen = torch.Generator().manual_seed(seed)
    correct = total = 0
    loss_sum = 0.0
    model.eval()
    for _ in range(batches):
        signals, labels = task.batch(batch_size, gen, **shift)
        signals, labels = signals.to(device), labels.to(device)
        with autocast_context(precision, device):
            logits, _ = model.forward_chunk(signals, model.initial_state(batch_size))
        last = logits[:, -1].float()
        loss_sum += F.cross_entropy(last, labels, reduction="sum").item()
        correct += (last.argmax(-1) == labels).sum().item()
        total += batch_size
    model.train()
    return {"accuracy": correct / total, "loss": loss_sum / total}


def run_one(cfg, model_kind, mode, seed, device, precision, logger, ckpt_dir) -> dict:
    task = PhasePairTask(cfg.task)
    if (cfg.model.vocab_size, cfg.model.input_dim) != (task.num_classes, task.CHANNELS):
        raise ValueError(f"model needs vocab_size={task.num_classes} and input_dim={task.CHANNELS} for this task")
    tc = cfg.train
    if tc.chunk_len < max(cfg.task.seq_len, cfg.task.eval_seq_len):
        raise ValueError("chunk_len is shorter than the sequences")
    model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=mode))
    set_seed(seed)
    model, extra = build_model(model_cfg, model_kind)
    model = model.to(device)
    opt = torch.optim.AdamW(_param_groups(model, model_cfg), lr=tc.lr, weight_decay=tc.weight_decay)
    train_gen = torch.Generator().manual_seed(seed)
    record = {"model": model_kind, "mode": mode, "seed": seed, "params": model.num_parameters(), **extra}
    train_time = 0.0
    for step in range(1, tc.steps + 1):
        signals, labels = task.batch(tc.batch_size, train_gen)
        signals, labels = signals.to(device), labels.to(device)
        with Timer(device) as timer:
            with autocast_context(precision, device):
                logits, _ = model.forward_chunk(signals, model.initial_state(tc.batch_size))
            loss = F.cross_entropy(logits[:, -1].float(), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item()
            opt.step()
        train_time += timer.elapsed
        if not math.isfinite(loss.item()):
            record.update(status="failed", reason=f"non-finite loss at step {step}")
            return record
        if step % tc.eval_every == 0 and step != tc.steps:
            ev = evaluate(model, task, {}, 2, tc.batch_size, 10_000 + seed, device, precision)
            entry = {"model": model_kind, "mode": mode, "seed": seed, "step": step, "train_loss": loss.item(),
                     "grad_norm": grad_norm, "progress_accuracy": ev["accuracy"]}
            logger.log(entry)
            print(json.dumps(entry), flush=True)
    with Timer(device) as eval_timer:
        final = {name: evaluate(model, task, shift, tc.eval_batches, tc.batch_size, 10_000 + seed + 1000 * i,
                                device, precision)
                 for i, (name, shift) in enumerate(cells(cfg.task).items())}
    probe, _ = task.batch(8, torch.Generator().manual_seed(4242))
    stability = stability_report(model, probe, device, precision)
    entry = {"model": model_kind, "mode": mode, "seed": seed, "step": tc.steps, "final_eval": final, "stability": stability}
    logger.log(entry)
    print(json.dumps(entry), flush=True)
    torch.save(model.state_dict(), ckpt_dir / f"{model_kind}_{mode}_seed{seed}.pt")
    tokens = tc.steps * tc.batch_size * cfg.task.seq_len
    record.update(status="ok", final_eval=final, chance_accuracy=1.0 / task.num_classes, train_seconds=train_time,
                  train_steps=tc.steps, train_tokens_per_second=tokens / train_time, eval_seconds=eval_timer.elapsed,
                  stability=stability, peak_rss_bytes=peak_rss_bytes())
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "phase.yaml"))
    p.add_argument("--model", default="chordnet", choices=MODEL_KINDS)
    p.add_argument("--modes", nargs="+", default=["full"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--lr", type=float, default=None, help="override train.lr")
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = p.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, field = key.split(".")
        sub = dataclasses.replace(getattr(cfg.model, section), **{field: yaml.safe_load(value)})
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, **{section: sub}))
    overrides = {k: v for k, v in (("steps", args.steps), ("device", args.device), ("lr", args.lr)) if v is not None}
    if overrides:
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, **overrides))
    device = resolve_device(cfg.train.device)
    precision = resolve_precision(cfg.train.precision, device)

    run_dir = make_run_dir(ROOT / "outputs", "expP_phase" + (f"_{args.tag}" if args.tag else ""))
    meta = run_metadata(device, precision, cfg.seed)
    meta.update(argv=sys.argv, model=args.model, overrides=args.set, modes=args.modes, seeds=args.seeds)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger = JsonlLogger(run_dir / "metrics.jsonl")
    print(f"run dir: {run_dir}", flush=True)
    results = []
    for mode in args.modes:
        for seed in args.seeds:
            results.append(run_one(cfg, args.model, mode, seed, device, precision, logger, run_dir))
            (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    for r in results:
        acc = {k: round(v["accuracy"], 3) for k, v in r.get("final_eval", {}).items()}
        print(r["model"], r["mode"], r["seed"], r["status"], acc, flush=True)


if __name__ == "__main__":
    main()
