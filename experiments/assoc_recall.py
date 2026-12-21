"""Experiment B: multi-pair associative recall (spec §12.1), ChordNet and Phase 3.x baselines.

Training samples (pairs, gap) per batch from task.train_pairs / task.train_gap with the
whole sequence in one chunk. Evaluation, without gradients, covers eval_pairs x eval_gaps
for in-distribution and held-out (key, value) combinations. Every model sees identical
sequences (same generators and seeds).

Usage:
    python experiments/assoc_recall.py --model chordnet --modes full --seeds 0 1 2
    python experiments/assoc_recall.py --model gru --modes disabled full --seeds 0 1 2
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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from chordnet import load_config  # noqa: E402
from chordnet.data import AssociativeRecallTask  # noqa: E402
from chordnet.training import (  # noqa: E402
    JsonlLogger,
    Timer,
    autocast_context,
    make_run_dir,
    peak_rss_bytes,
    peak_vram,
    resolve_device,
    resolve_precision,
    run_metadata,
    set_seed,
)
from delayed_recall import MODEL_KINDS, build_model  # noqa: E402


@torch.no_grad()
def evaluate(model, task, pairs, gap, held_out, batches, batch_size, seed, device, precision) -> dict:
    gen = torch.Generator().manual_seed(seed + 1000 * pairs + gap + (500_000 if held_out else 0))
    correct = total = 0
    loss_sum = 0.0
    model.eval()
    for _ in range(batches):
        tokens, targets = task.batch(batch_size, pairs, gap, gen, held_out_query=held_out)
        tokens, targets = tokens.to(device), targets.to(device)
        with autocast_context(precision, device):
            logits, _ = model.forward_chunk(tokens, model.initial_state(batch_size))
        last = logits[:, -1].float()
        loss_sum += F.cross_entropy(last, targets, reduction="sum").item()
        correct += (last.argmax(-1) == targets).sum().item()
        total += batch_size
    model.train()
    return {"accuracy": correct / total, "loss": loss_sum / total}


def _param_groups(model, model_cfg):
    """All parameters at the default weight decay, except learned excitation scales when
    oscillator.scale_decay is false (weight decay 0)."""
    if model_cfg.oscillator.scale_decay:
        return model.parameters()
    names = ("log_scale", "log_gain")
    scale = [p for n, p in model.named_parameters() if n.split(".")[-1] in names]
    rest = [p for n, p in model.named_parameters() if n.split(".")[-1] not in names]
    return [{"params": rest}, {"params": scale, "weight_decay": 0.0}]


def final_stability(model, task, device, precision) -> dict | None:
    gen = torch.Generator().manual_seed(4242)
    tokens, _ = task.batch(8, max(task.cfg.eval_pairs), max(task.cfg.eval_gaps), gen)
    return stability_report(model, tokens, device, precision)


@torch.no_grad()
def stability_report(model, tokens, device, precision) -> dict | None:
    """Stability and amplitude diagnostics of the oscillator bank on a probe batch (None for GRU transport)."""
    if not hasattr(model, "bank"):
        return None
    trace: dict = {}
    model.eval()
    with autocast_context(precision, device):
        _, state = model.forward_chunk(tokens.to(device), model.initial_state(8), trace)
    model.train()
    # no K_t is traced when kappa = 0 (the bank is uncoupled)
    out = model.bank.stability_diagnostics(torch.cat(trace["k"], dim=0) if "k" in trace else None)
    # amplitude regime (Phase 3.z excitation ablation): end-of-sequence state RMS and drive scale
    out["x_rms"] = state.x.pow(2).mean().sqrt().item()
    out["v_rms"] = state.v.pow(2).mean().sqrt().item()
    out["drive_scale_mean"] = model.bank.excitation_scale().mean().item()
    out["x_rms_per_mode"] = state.x.pow(2).mean(0).sqrt().tolist()
    out["drive_scale_per_mode"] = model.bank.excitation_scale().tolist()
    # init (calibrated) scale, so learned/initial ratios can be read for calibrated_learned
    if hasattr(model.bank, "log_gain"):
        out["log_gain"] = model.bank.log_gain.item()
    out["init_scale_per_mode"] = model.bank.calibrated_scale.tolist()
    out["omega"] = model.bank.omega.tolist()
    return out


class BindAux(nn.Module):
    """Auxiliary pair-identity loss on the write features c_write (spec B13, arm G2B).

    A linear head reads c_write at the SEP (or, spec B14, the value token) of every stored pair and
    predicts key * num_values + value.
    The head is not part of the model, so checkpoints keep the model's state dict unchanged.
    """

    def __init__(self, model, task, weight: float, position: str = "sep"):
        super().__init__()
        if position not in ("sep", "value"):
            raise ValueError(f"aux bind position must be sep or value, got {position!r}")
        self.offset = 2 if position == "sep" else 1  # SEP or value token of each pair (spec B14)
        if model.transport == "osc_read":
            raise ValueError("aux bind loss needs pair_features on the write path")
        self.task, self.weight = task, weight
        self.head = nn.Linear(model.cfg.pair_features.dim, task.cfg.num_keys * task.cfg.num_values)
        self._c = []
        model.pair_features.register_forward_hook(self._record)

    def _record(self, mod, inp, out) -> None:  # training steps only; evaluation runs under no_grad
        if torch.is_grad_enabled():
            self._c.append(out)

    def loss(self, tokens: torch.Tensor, pairs: int) -> torch.Tensor:
        c = torch.stack(self._c, dim=1).float()
        self._c = []
        pos = 3 * torch.arange(pairs, device=tokens.device)
        nk, nv = self.task.cfg.num_keys, self.task.cfg.num_values
        target = tokens[:, pos] * nv + tokens[:, pos + 1] - nk
        logits = self.head(c[:, pos + self.offset])
        return self.weight * F.cross_entropy(logits.reshape(-1, nk * nv), target.reshape(-1))


class DivAux:
    """Unsupervised write-diversity loss (spec B20, arm G2DIV): mean squared correlation between
    different dimensions of the memory candidate tanh(W_m z) at the SEP of every pair, over the
    batch. No pair labels, no extra parameters."""

    def __init__(self, model, weight: float):
        self.weight = weight
        self._c = []
        model.memory.candidate.register_forward_hook(self._record)

    def _record(self, mod, inp, out) -> None:  # training steps only; evaluation runs under no_grad
        if torch.is_grad_enabled():
            self._c.append(out)

    def raw(self, pairs: int) -> torch.Tensor:
        c = torch.tanh(torch.stack(self._c, dim=1).float())  # (B, T, D)
        self._c = []
        x = c[:, 3 * torch.arange(pairs, device=c.device) + 2].reshape(-1, c.shape[-1])
        x = x - x.mean(0)
        x = x / (x.norm(dim=0) + 1e-6)
        corr = x.T @ x
        d = corr.shape[0]
        off = corr - torch.diag(torch.diag(corr))
        return off.pow(2).sum() / (d * (d - 1))

    def loss(self, pairs: int) -> torch.Tensor:
        return self.weight * self.raw(pairs)


def run_one(cfg, model_kind, mode, seed, device, precision, logger, ckpt_dir=None, aux_bind=0.0,
            aux_bind_pos="sep", aux_div=0.0, param_target=None) -> dict:
    task = AssociativeRecallTask(cfg.task)
    if task.vocab_size != cfg.model.vocab_size:
        raise ValueError(f"model.vocab_size={cfg.model.vocab_size} but task needs {task.vocab_size}")
    tc = cfg.train
    longest = task.seq_len(cfg.task.train_pairs[1], cfg.task.train_gap[1])
    if tc.chunk_len < longest:
        raise ValueError(f"chunk_len={tc.chunk_len} < longest training sequence {longest}")
    model_cfg = dataclasses.replace(cfg.model, memory=dataclasses.replace(cfg.model.memory, mode=mode))
    set_seed(seed)
    model, extra = build_model(model_cfg, model_kind, param_target)
    model = model.to(device)
    groups = _param_groups(model, model_cfg)
    groups = groups if isinstance(groups, list) else [{"params": list(groups)}]
    aux = None
    if aux_bind > 0:
        aux = BindAux(model, task, aux_bind, aux_bind_pos).to(device)
        groups.append({"params": list(aux.head.parameters())})
    div = DivAux(model, aux_div) if aux_div > 0 else None
    opt = torch.optim.AdamW(groups, lr=tc.lr, weight_decay=tc.weight_decay)
    train_gen = torch.Generator().manual_seed(seed)
    eval_seed = 10_000 + seed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    record = {"model": model_kind, "mode": mode, "seed": seed, "params": model.num_parameters(), **extra}
    train_time, tokens_seen = 0.0, 0
    for step in range(1, tc.steps + 1):
        pairs, gap = task.sample_train(train_gen)
        tokens, targets = task.batch(tc.batch_size, pairs, gap, train_gen)
        tokens, targets = tokens.to(device), targets.to(device)
        with Timer(device) as timer:
            with autocast_context(precision, device):
                logits, _ = model.forward_chunk(tokens, model.initial_state(tc.batch_size))
            loss = F.cross_entropy(logits[:, -1].float(), targets)
            total = loss if aux is None else loss + aux.loss(tokens, pairs)
            if div is not None:
                total = total + div.loss(pairs)
            opt.zero_grad(set_to_none=True)
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip).item()
            opt.step()
        train_time += timer.elapsed
        tokens_seen += tokens.numel()
        if not math.isfinite(loss.item()):
            record.update(status="failed", reason=f"non-finite loss at step {step}")
            return record
        if step % tc.eval_every == 0 and step != tc.steps:
            ev = evaluate(model, task, cfg.task.train_pairs[1], cfg.task.train_gap[1], False, 2,
                          tc.batch_size, eval_seed, device, precision)
            entry = {"model": model_kind, "mode": mode, "seed": seed, "step": step, "train_loss": loss.item(),
                     "grad_norm": grad_norm, "progress_pairs": cfg.task.train_pairs[1],
                     "progress_accuracy": ev["accuracy"]}
            logger.log(entry)
            print(json.dumps(entry), flush=True)
    final = {}
    with Timer(device) as eval_timer:
        for split, held in (("in_dist", False), ("held_out", True)):
            for pairs in cfg.task.eval_pairs:
                for gap in cfg.task.eval_gaps:
                    final[f"{split}/p{pairs}/g{gap}"] = evaluate(model, task, pairs, gap, held, tc.eval_batches,
                                                                 tc.batch_size, eval_seed, device, precision)
    entry = {"model": model_kind, "mode": mode, "seed": seed, "step": tc.steps, "final_eval": final,
             "stability": final_stability(model, task, device, precision)}
    logger.log(entry)
    print(json.dumps(entry), flush=True)
    if ckpt_dir is not None:  # trained weights, so later evaluations and probes need no retraining
        torch.save(model.state_dict(), ckpt_dir / f"{model_kind}_{mode}_seed{seed}.pt")
    record.update(status="ok", final_eval=final, chance_accuracy=1.0 / cfg.task.num_values,
                  train_seconds=train_time, train_tokens=tokens_seen, train_steps=tc.steps, train_tokens_per_second=tokens_seen / train_time,
                  eval_seconds=eval_timer.elapsed, stability=entry["stability"], peak_rss_bytes=peak_rss_bytes(),
                  **peak_vram(device))
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "assoc.yaml"))
    p.add_argument("--model", default="chordnet", choices=MODEL_KINDS)
    p.add_argument("--modes", nargs="+", default=["full"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--precision", default=None, choices=("fp32", "bf16"))
    p.add_argument("--lr", type=float, default=None, help="override train.lr (spec B24)")
    p.add_argument("--param-target", type=int, default=None,
                   help="parameter count the baseline is sized to; default: plain ChordNet (spec B24)")
    p.add_argument("--tag", default="")
    p.add_argument("--aux-bind", type=float, default=0.0,
                   help="weight of the auxiliary pair-identity loss on c_write (spec B13); 0 = off")
    p.add_argument("--aux-bind-pos", default="sep", choices=("sep", "value"),
                   help="token of each pair where the auxiliary loss reads c_write (spec B14)")
    p.add_argument("--aux-div", type=float, default=0.0,
                   help="weight of the write-diversity loss on the memory candidate at SEP (spec B20); 0 = off")
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = p.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, value = item.split("=", 1)
        section, field = key.split(".")
        sub = dataclasses.replace(getattr(cfg.model, section), **{field: yaml.safe_load(value)})
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, **{section: sub}))
    overrides = {k: v for k, v in (("steps", args.steps), ("device", args.device), ("precision", args.precision),
                                        ("lr", args.lr)) if v is not None}
    if overrides:
        cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, **overrides))
    device = resolve_device(cfg.train.device)
    precision = resolve_precision(cfg.train.precision, device)

    run_dir = make_run_dir(ROOT / "outputs", "expB_assoc" + (f"_{args.tag}" if args.tag else ""))
    meta = run_metadata(device, precision, cfg.seed)
    meta.update(argv=sys.argv, model=args.model, overrides=args.set, modes=args.modes, seeds=args.seeds,
                aux_bind=args.aux_bind, aux_bind_pos=args.aux_bind_pos, aux_div=args.aux_div,
                task_token_map=AssociativeRecallTask(cfg.task).token_map())
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    logger = JsonlLogger(run_dir / "metrics.jsonl")
    print(f"run dir: {run_dir}", flush=True)

    results = []
    for mode in args.modes:
        for seed in args.seeds:
            try:
                results.append(run_one(cfg, args.model, mode, seed, device, precision, logger, run_dir,
                                       aux_bind=args.aux_bind, aux_bind_pos=args.aux_bind_pos,
                                       aux_div=args.aux_div, param_target=args.param_target))
            except torch.cuda.OutOfMemoryError as exc:
                results.append({"model": args.model, "mode": mode, "seed": seed, "status": "oom", "reason": str(exc)})
                torch.cuda.empty_cache()
            (run_dir / "results.json").write_text(json.dumps(results, indent=2))

    pairs, gaps = cfg.task.eval_pairs, cfg.task.eval_gaps
    tp, tg = cfg.task.train_pairs[1], cfg.task.train_gap[1]
    cols = [f"P{p}/G{g}{'*' if p > tp or g > tg else ''}" for p in pairs for g in gaps]
    lines = [f"| model | memory | seed | split | {' | '.join(cols)} | train tok/s |", "|" + "---|" * (5 + len(cols))]
    for r in results:
        if r.get("status") != "ok":
            lines.append(f"| {r['model']} | {r['mode']} | {r['seed']} | {r.get('status')} |")
            continue
        for split in ("in_dist", "held_out"):
            accs = " | ".join(f"{r['final_eval'][f'{split}/p{p}/g{g}']['accuracy']:.3f}" for p in pairs for g in gaps)
            lines.append(f"| {r['model']} | {r['mode']} | {r['seed']} | {split} | {accs} | {r['train_tokens_per_second']:.0f} |")
    lines.append(f"\n`*` = pairs or gap above the trained maximum ({tp} pairs, gap {tg}). Chance {1 / cfg.task.num_values:.4f}.")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
