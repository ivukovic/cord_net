"""Experiment B2: temporal XOR with distractors (spec §12.4), ChordNet variants and the GRU-transport control.

Training samples three gap segments per batch from task.train_gap, whole sequence in one chunk.
Evaluation, without gradients, uses g1 = g2 = g3 = g for each eval gap. Every model sees identical
sequences (same generators and seeds).

Usage:
    python experiments/xor_recall.py --model chordnet --seeds 0 1 2 3 4 --set oscillator.excitation_scaling=calibrated_global
    python experiments/xor_recall.py --model chordnet_rnn --seeds 0 1 2 3 4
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
from chordnet.baselines import BASELINE_KINDS  # noqa: E402
from chordnet.data import TemporalXorTask  # noqa: E402
from chordnet.training import (  # noqa: E402
    JsonlLogger,
    Timer,
    autocast_context,
    make_run_dir,
    peak_vram,
    resolve_device,
    resolve_precision,
    run_metadata,
    set_seed,
)
from delayed_recall import build_model  # noqa: E402


@torch.no_grad()
def evaluate(model, task, gaps, batches, batch_size, seed, device, precision) -> dict:
    """gaps: (g1, g2, g3). Equal gaps keep the generator seed of the first B2 runs."""
    g1, g2, g3 = gaps
    offset = 1000 * g1 if g1 == g2 == g3 else 7_000_000 + 10_000 * g1 + 100 * g2 + g3
    gen = torch.Generator().manual_seed(seed + offset)
    correct = total = 0
    loss_sum = 0.0
    model.eval()
    for _ in range(batches):
        tokens, targets = task.batch(batch_size, gaps, gen)
        tokens, targets = tokens.to(device), targets.to(device)
        with autocast_context(precision, device):
            logits, _ = model.forward_chunk(tokens, model.initial_state(batch_size))
        last = logits[:, -1].float()
        loss_sum += F.cross_entropy(last, targets, reduction="sum").item()
        correct += (last.argmax(-1) == targets).sum().item()
        total += batch_size
    model.train()
    return {"accuracy": correct / total, "loss": loss_sum / total}


def run_one(cfg, model_kind, mode, seed, device, precision, logger, ckpt_dir=None) -> dict:
    task = TemporalXorTask(cfg.task)
    if task.vocab_size != cfg.model.vocab_size:
        raise ValueError(f"model.vocab_size={cfg.model.vocab_size} but task needs {task.vocab_size}")
    tc = cfg.train
    ghi = max([cfg.task.train_gap[1]] + [t[2] for t in cfg.task.train_gap_schedule])
    phase_ends = {t[0] for t in cfg.task.train_gap_schedule}
    longest = task.seq_len((ghi, ghi, ghi))
    if tc.chunk_len < longest:
        raise ValueError(f"chunk_len={tc.chunk_len} < longest training sequence {longest}")
    model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=mode))
    if model_kind != "chordnet":
        build_model(model_cfg, model_kind)  # size search consumes RNG; reseed below
    set_seed(seed)
    model, extra = build_model(model_cfg, model_kind)
    model = model.to(device)
    opt = torch.optim.AdamW(_param_groups(model, model_cfg), lr=tc.lr, weight_decay=tc.weight_decay)
    train_gen = torch.Generator().manual_seed(seed)
    eval_seed = 10_000 + seed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    record = {"model": model_kind, "mode": mode, "seed": seed, "params": model.num_parameters(), **extra}
    train_time, tokens_seen = 0.0, 0

    def save_ckpt(at_step: int) -> None:  # model and optimizer, to resume or diagnose a phase
        if ckpt_dir is not None:
            torch.save({"step": at_step, "model": model.state_dict(), "optimizer": opt.state_dict()},
                       ckpt_dir / f"{model_kind}_{mode}_seed{seed}_step{at_step}.ckpt")

    for step in range(1, tc.steps + 1):
        tokens, targets = task.batch(tc.batch_size, task.sample_train(train_gen, step), train_gen)
        tokens, targets = tokens.to(device), targets.to(device)
        with Timer(device) as timer:
            with autocast_context(precision, device):
                logits, _ = model.forward_chunk(tokens, model.initial_state(tc.batch_size))
            loss = F.cross_entropy(logits[:, -1].float(), targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item()
            opt.step()
        train_time += timer.elapsed
        tokens_seen += tokens.numel()
        if not math.isfinite(loss.item()):
            record.update(status="failed", reason=f"non-finite loss at step {step}")
            return record
        if step % tc.eval_every == 0 and step != tc.steps:
            ev = evaluate(model, task, (ghi, ghi, ghi), 2, tc.batch_size, eval_seed, device, precision)
            entry = {"model": model_kind, "mode": mode, "seed": seed, "step": step, "train_loss": loss.item(),
                     "grad_norm": grad_norm, "progress_gap": ghi, "progress_accuracy": ev["accuracy"]}
            logger.log(entry)
            print(json.dumps(entry), flush=True)
        if step in phase_ends and step != tc.steps:  # end of a curriculum phase
            phase = {f"g{g}": evaluate(model, task, (g, g, g), tc.eval_batches, tc.batch_size, eval_seed, device,
                                       precision)["accuracy"] for g in cfg.task.eval_gaps if g <= 64}
            entry = {"model": model_kind, "mode": mode, "seed": seed, "step": step, "phase_eval": phase}
            logger.log(entry)
            print(json.dumps(entry), flush=True)
            record.setdefault("phase_eval", {})[str(step)] = phase
            save_ckpt(step)
    with Timer(device) as eval_timer:
        final = {f"g{g}": evaluate(model, task, (g, g, g), tc.eval_batches, tc.batch_size, eval_seed, device, precision)
                 for g in cfg.task.eval_gaps}
        for t in cfg.task.eval_gap_triples:
            final["g" + "-".join(map(str, t))] = evaluate(model, task, t, tc.eval_batches, tc.batch_size, eval_seed,
                                                          device, precision)
    probe, _ = task.batch(8, (max(cfg.task.eval_gaps),) * 3, torch.Generator().manual_seed(4242))
    entry = {"model": model_kind, "mode": mode, "seed": seed, "step": tc.steps, "final_eval": final,
             "stability": stability_report(model, probe, device, precision)}
    logger.log(entry)
    print(json.dumps(entry), flush=True)
    if ckpt_dir is not None:  # trained weights, so later evaluations need no retraining
        torch.save(model.state_dict(), ckpt_dir / f"{model_kind}_{mode}_seed{seed}.pt")
        if phase_ends:
            save_ckpt(tc.steps)
    record.update(status="ok", final_eval=final, chance_accuracy=0.5, train_seconds=train_time,
                  train_tokens=tokens_seen, train_steps=tc.steps, train_tokens_per_second=tokens_seen / train_time, eval_seconds=eval_timer.elapsed,
                  stability=entry["stability"], **peak_vram(device))
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "xor.yaml"))
    p.add_argument("--model", default="chordnet", choices=("chordnet", "chordnet_rnn") + BASELINE_KINDS)
    p.add_argument("--modes", nargs="+", default=["full"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--precision", default=None, choices=("fp32", "bf16"))
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = p.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, field = key.split(".")
        sub = dataclasses.replace(getattr(cfg.model, section), **{field: yaml.safe_load(value)})
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, **{section: sub}))
    overrides = {k: v for k, v in (("steps", args.steps), ("device", args.device), ("precision", args.precision)) if v is not None}
    if overrides:
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, **overrides))
    device = resolve_device(cfg.train.device)
    precision = resolve_precision(cfg.train.precision, device)

    run_dir = make_run_dir(ROOT / "outputs", "expB2_xor" + (f"_{args.tag}" if args.tag else ""))
    meta = run_metadata(device, precision, cfg.seed)
    meta.update(argv=sys.argv, model=args.model, overrides=args.set, modes=args.modes, seeds=args.seeds,
                task_token_map=TemporalXorTask(cfg.task).token_map())
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger = JsonlLogger(run_dir / "metrics.jsonl")
    print(f"run dir: {run_dir}", flush=True)

    results = []
    for mode in args.modes:
        for seed in args.seeds:
            try:
                results.append(run_one(cfg, args.model, mode, seed, device, precision, logger, run_dir))
            except torch.cuda.OutOfMemoryError as exc:
                results.append({"model": args.model, "mode": mode, "seed": seed, "status": "oom", "reason": str(exc)})
                torch.cuda.empty_cache()
            (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    tg = max([cfg.task.train_gap[1]] + [t[2] for t in cfg.task.train_gap_schedule])
    keys = [f"g{g}" for g in cfg.task.eval_gaps] + ["g" + "-".join(map(str, t)) for t in cfg.task.eval_gap_triples]
    cols = [k.upper() + ("*" if max(map(int, k[1:].split("-"))) > tg else "") for k in keys]
    lines = [f"| model | memory | seed | {' | '.join(cols)} | train tok/s |", "|" + "---|" * (4 + len(cols))]
    for r in results:
        if r.get("status") != "ok":
            lines.append(f"| {r['model']} | {r['mode']} | {r['seed']} | {r.get('status')} |")
            continue
        accs = " | ".join(f"{r['final_eval'][k]['accuracy']:.3f}" for k in keys)
        lines.append(f"| {r['model']} | {r['mode']} | {r['seed']} | {accs} | {r['train_tokens_per_second']:.0f} |")
    lines.append(f"\n`*` = gap above the trained maximum ({tg}). Chance 0.5.")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
