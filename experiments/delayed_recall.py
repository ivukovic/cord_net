"""Phase 2 experiment: marked delayed recall with interference, memory on vs off (spec §14).

Training samples delays from task.train_delay with the whole sequence in one chunk;
evaluation runs at task.eval_delays (including untrained, longer delays) without
gradients.

Usage:
    python experiments/delayed_recall.py --modes full disabled --interfering 0 4 --seeds 0

Every run writes to a new directory under outputs/. CUDA OOM is recorded as a failure.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from chordnet import ChordNet, load_config  # noqa: E402
from chordnet.baselines import BASELINE_KINDS, BaselineModel, matched_size  # noqa: E402
from chordnet.data import DelayedRecallTask  # noqa: E402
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


@torch.no_grad()
def evaluate(model, task, delay, batches, batch_size, seed, device, precision) -> dict:
    """Forward-only evaluation at one delay. Sequences may be longer than any training chunk."""
    gen = torch.Generator().manual_seed(seed + delay)
    correct = total = 0
    loss_sum = 0.0
    model.eval()
    for _ in range(batches):
        tokens, targets = task.batch(batch_size, delay, gen)
        tokens, targets = tokens.to(device), targets.to(device)
        with autocast_context(precision, device):
            logits, _ = model.forward_chunk(tokens, model.initial_state(batch_size))
        last = logits[:, -1].float()
        loss_sum += F.cross_entropy(last, targets, reduction="sum").item()
        correct += (last.argmax(-1) == targets).sum().item()
        total += batch_size
    model.train()
    return {"accuracy": correct / total, "loss": loss_sum / total}


@torch.no_grad()
def diagnose(model, task, delay, batch_size, seed, device, precision, k_stride=1) -> dict:
    """Stability with the real coupling K_t and memory gate statistics (spec §5.4, §6.4).

    Runs one batch at `delay`; evaluates the frozen-coupling Euler-Cromer spectral radius
    for every k_stride-th token's K_t (all rows) and reports the worst case.
    """
    gen = torch.Generator().manual_seed(seed + 7 * delay + 1)
    tokens, _ = task.batch(batch_size, delay, gen)
    trace: dict = {}
    model.eval()
    with autocast_context(precision, device):
        model.forward_chunk(tokens.to(device), model.initial_state(batch_size), trace)
    model.train()
    ks = torch.cat(trace["k"][::k_stride], dim=0) if "k" in trace else None
    out = {"delay": delay}
    if hasattr(model, "bank"):
        out["stability"] = model.bank.stability_diagnostics(ks)
        out["stability_no_coupling"] = model.bank.stability_diagnostics(None)
    for key in ("write", "erase", "read", "saturation"):
        if key in trace:
            vals = torch.stack(trace[key]).float().cpu()
            out[key] = {"mean": vals.mean().item(), "max": vals.max().item(), "last": vals[-1].item()}
    return out


HYBRID_KINDS = ("chordnet_osc_write", "chordnet_osc_read", "chordnet_gru_gru", "chordnet_osc_osc")
MODEL_KINDS = ("chordnet", "chordnet_rnn") + HYBRID_KINDS + BASELINE_KINDS


def build_model(model_cfg, model_kind, param_target=None):
    """ChordNet, or a parameter-matched Phase 3.x baseline (same memory mode).

    param_target: parameter count a baseline is sized to; default: plain ChordNet. Spec B24 sizes
    the baselines to the two-transport model instead.
    """
    if model_kind == "chordnet":
        return ChordNet(model_cfg), {}
    # reference: plain ChordNet, without the two-transport-only writer_features (spec B10)
    ref_cfg = dataclasses.replace(model_cfg, pair_features=dataclasses.replace(model_cfg.pair_features, writer_features=None))
    target = sum(p.numel() for p in ChordNet(ref_cfg).parameters())  # built even when unused: keeps the RNG stream
    target = param_target or target
    if model_kind == "chordnet_rnn":  # Phase 3.z: GRU transport, rest of ChordNet unchanged
        return ChordNet(model_cfg, transport="gru"), {"param_target": target}
    if model_kind in HYBRID_KINDS:  # spec B5, B6: memory path isolation, two-transport control
        return ChordNet(model_cfg, transport=model_kind.removeprefix("chordnet_")), {"param_target": target}
    size, n = matched_size(model_cfg, model_kind, target)
    return BaselineModel(model_cfg, model_kind, size), {"baseline_size": size, "param_target": target}


def run_one(cfg, mode, interfering, seed, device, precision, logger, ckpt_dir=None, model_kind="chordnet") -> dict:
    task = DelayedRecallTask(dataclasses.replace(cfg.task, num_interfering=interfering))
    if task.vocab_size != cfg.model.vocab_size:
        raise ValueError(f"model.vocab_size={cfg.model.vocab_size} but task needs {task.vocab_size}")
    tc = cfg.train
    max_len = task.seq_len(cfg.task.train_delay[1])
    if tc.chunk_len < max_len:
        raise ValueError(f"chunk_len={tc.chunk_len} < longest training sequence {max_len}: gradient would not reach the key")
    model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=mode))
    set_seed(seed)
    model, extra = build_model(model_cfg, model_kind)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    train_gen = torch.Generator().manual_seed(seed)
    eval_seed = 10_000 + seed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    record = {"model": model_kind, "mode": mode, "interfering": interfering, "seed": seed,
              "params": model.num_parameters(), **extra}
    train_time, tokens_seen = 0.0, 0
    for step in range(1, tc.steps + 1):
        delay = task.sample_train_delay(train_gen)
        tokens, targets = task.batch(tc.batch_size, delay, train_gen)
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
            # cheap progress check at the longest trained delay
            ev = evaluate(model, task, cfg.task.train_delay[1], 2, tc.batch_size, eval_seed, device, precision)
            diag = diagnose(model, task, cfg.task.train_delay[1], 8, eval_seed, device, precision)
            entry = {"mode": mode, "interfering": interfering, "seed": seed, "step": step,
                     "train_loss": loss.item(), "grad_norm": grad_norm,
                     "progress_delay": cfg.task.train_delay[1], "progress_accuracy": ev["accuracy"],
                     "diagnostics": diag}
            logger.log(entry)
            print(json.dumps(entry), flush=True)

    final = {}
    with Timer(device) as eval_timer:
        for delay in cfg.task.eval_delays:
            final[str(delay)] = evaluate(model, task, delay, tc.eval_batches, tc.batch_size, eval_seed, device, precision)
    entry = {"mode": mode, "interfering": interfering, "seed": seed, "step": tc.steps, "final_eval": final,
             "diagnostics": [diagnose(model, task, d, 8, eval_seed, device, precision,
                                      k_stride=max(1, task.seq_len(d) // 128))
                             for d in cfg.task.eval_delays]}
    if hasattr(model, "bank"):
        entry["omega_dt_max"] = (model.bank.omega.detach().max() * model.cfg.oscillator.dt).item()
        entry["zeta_max"] = model.bank.zeta.max().item()
    entry["model"] = model_kind
    logger.log(entry)
    print(json.dumps(entry), flush=True)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(exist_ok=True)
        path = ckpt_dir / f"{model_kind}_{mode}_i{interfering}_s{seed}.pt"
        torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "mode": mode, "model_kind": model_kind,
                    **extra,
                    "interfering": interfering, "seed": seed}, path)
        record["checkpoint"] = str(path.relative_to(ROOT))
    record.update(
        status="ok",
        final_eval=final,
        final_diagnostics=entry["diagnostics"],
        chance_accuracy=1.0 / cfg.task.num_symbols,
        train_seconds=train_time,
        train_tokens_per_second=tokens_seen / train_time,
        eval_seconds=eval_timer.elapsed,
        **peak_vram(device),
    )
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "small.yaml"))
    p.add_argument("--modes", nargs="+", default=["full", "disabled"])
    p.add_argument("--interfering", type=int, nargs="+", default=[0, 4])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=None, help="override train.steps")
    p.add_argument("--device", default=None, help="override train.device")
    p.add_argument("--tag", default="", help="suffix for the run directory name")
    p.add_argument("--save-checkpoints", action="store_true", help="save final weights per run")
    p.add_argument("--model", default="chordnet", choices=MODEL_KINDS)
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE",
                   help="model config override, e.g. oscillator.kappa=0 (logged in config.json)")
    args = p.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, field = key.split(".")
        sub = dataclasses.replace(getattr(cfg.model, section), **{field: yaml.safe_load(value)})
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, **{section: sub}))
    overrides = {k: v for k, v in (("steps", args.steps), ("device", args.device)) if v is not None}
    if overrides:
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, **overrides))
    device = resolve_device(cfg.train.device)
    precision = resolve_precision(cfg.train.precision, device)

    run_dir = make_run_dir(ROOT / "outputs", "phase2_marked_recall" + (f"_{args.tag}" if args.tag else ""))
    meta = run_metadata(device, precision, cfg.seed)
    meta.update(argv=sys.argv, model=args.model, overrides=args.set, modes=args.modes, interfering=args.interfering, seeds=args.seeds,
                task_token_map=DelayedRecallTask(cfg.task).token_map())
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger = JsonlLogger(run_dir / "metrics.jsonl")
    print(f"run dir: {run_dir}", flush=True)

    results = []
    for interfering in args.interfering:
        for mode in args.modes:
            for seed in args.seeds:
                try:
                    results.append(run_one(cfg, mode, interfering, seed, device, precision, logger,
                                           run_dir / "checkpoints" if args.save_checkpoints else None,
                                           args.model))
                except torch.cuda.OutOfMemoryError as exc:
                    results.append({"mode": mode, "interfering": interfering, "seed": seed, "status": "oom", "reason": str(exc)})
                    torch.cuda.empty_cache()
                (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    delays = list(cfg.task.eval_delays)
    trained_max = cfg.task.train_delay[1]
    header = " | ".join(f"acc@{d}{'*' if d > trained_max else ''}" for d in delays)
    lines = [f"| interfering | memory | seed | status | {header} | train tok/s |",
             "|" + "---|" * (5 + len(delays))]
    for r in results:
        if r["status"] != "ok":
            lines.append(f"| {r['interfering']} | {r['mode']} | {r['seed']} | {r['status']} |" + " |" * (len(delays) + 1))
            continue
        accs = " | ".join(f"{r['final_eval'][str(d)]['accuracy']:.3f}" for d in delays)
        lines.append(f"| {r['interfering']} | {r['mode']} | {r['seed']} | ok | {accs} | {r['train_tokens_per_second']:.0f} |")
    lines.append(f"\n`*` = delay longer than any training delay (train_delay max {trained_max}). "
                 f"Chance accuracy {1 / cfg.task.num_symbols:.4f}.")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
