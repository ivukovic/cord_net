"""Throughput benchmark: CPU vs CUDA for ChordNet training steps (spec §9.3).

Measures forward+backward+optimizer tokens/s over a grid of N (strings) and batch size.
Small N is kernel-launch bound on GPU; larger batches and N amortize launch overhead.
Results are measured, not extrapolated; OOM is recorded per cell.

Usage:
    python experiments/benchmark_device.py --strings 32 128 --batch 64 256 1024 --devices cpu cuda
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chordnet import ChordNet, load_config  # noqa: E402
from chordnet.training import Timer, autocast_context, make_run_dir, peak_vram, resolve_precision, run_metadata  # noqa: E402


def bench_cell(cfg, n, batch, seq_len, device, precision, warmup, steps) -> dict:
    model_cfg = dataclasses.replace(
        cfg.model,
        oscillator=dataclasses.replace(cfg.model.oscillator, num_strings=n),
        coupling=dataclasses.replace(cfg.model.coupling, context_dim=cfg.model.embed_dim + n),
    )
    torch.manual_seed(0)
    model = ChordNet(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens = torch.randint(0, model_cfg.vocab_size, (batch, seq_len), device=device)
    targets = torch.randint(0, model_cfg.vocab_size, (batch,), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def step():
        with autocast_context(precision, device):
            logits, _ = model.forward_chunk(tokens, model.initial_state(batch))
        loss = F.cross_entropy(logits[:, -1].float(), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    with Timer(device) as t:
        for _ in range(steps):
            step()
    return {
        "strings": n,
        "batch": batch,
        "seq_len": seq_len,
        "device": str(device),
        "precision": precision,
        "params": model.num_parameters()["total"],
        "step_seconds": t.elapsed / steps,
        "tokens_per_second": batch * seq_len * steps / t.elapsed,
        **peak_vram(device),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "small.yaml"))
    p.add_argument("--strings", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--batch", type=int, nargs="+", default=[64, 256, 1024])
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    args = p.parse_args()

    cfg = load_config(args.config)
    run_dir = make_run_dir(ROOT / "outputs", "benchmark_device")
    devices = [torch.device(d) for d in args.devices if d != "cuda" or torch.cuda.is_available()]
    meta = run_metadata(devices[-1], "mixed", cfg.seed)
    meta.update(argv=sys.argv, torch_threads=torch.get_num_threads())
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"run dir: {run_dir}", flush=True)

    results = []
    for device in devices:
        precision = resolve_precision(cfg.train.precision, device)
        for n in args.strings:
            for batch in args.batch:
                try:
                    r = bench_cell(cfg, n, batch, args.seq_len, device, precision, args.warmup, args.steps)
                    r["status"] = "ok"
                except torch.cuda.OutOfMemoryError as exc:
                    r = {"strings": n, "batch": batch, "device": str(device), "status": "oom", "reason": str(exc)[:200]}
                    torch.cuda.empty_cache()
                results.append(r)
                print(json.dumps(r), flush=True)
                (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    lines = ["| device | precision | N | batch | tok/s | step s | peak alloc MiB |", "|---|---|---|---|---|---|---|"]
    for r in results:
        if r["status"] != "ok":
            lines.append(f"| {r['device']} | | {r['strings']} | {r['batch']} | {r['status']} | | |")
            continue
        peak = r["peak_allocated_bytes"]
        lines.append(
            f"| {r['device']} | {r['precision']} | {r['strings']} | {r['batch']} | {r['tokens_per_second']:.0f} | "
            f"{r['step_seconds']:.3f} | {'' if peak is None else f'{peak / 2**20:.0f}'} |"
        )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
