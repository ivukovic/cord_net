"""CNRM-0: key-value episode test of memories with equal state size (spec §14 Phase 3.y, CNRM-0).

Usage:
    python experiments/cnrm0.py --arm resonant --seeds 0
    python experiments/cnrm0.py --arm vector --lr 0.001 --seeds 0 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chordnet.cnrm import KINDS, EpisodeModel, EpisodeTask  # noqa: E402
from chordnet.training import Timer, make_run_dir, peak_rss_bytes, resolve_device, run_metadata, set_seed  # noqa: E402


def cells(ev: dict) -> dict[str, tuple[int, dict]]:
    """Evaluation cells: name -> (pairs, generator options). Queries are present unless stated."""
    if "gaps" in ev:  # CNRM-1: every cell has a gap between the last write and the read
        g, noise, sim = ev["gap"], ev["query_noise"][0], ev["similarity"]
        out = {f"p{p}": (p, {"absent": 0.0, "gap": g}) for p in ev["pairs"]}
        out.update({f"p16_gap{x}": (16, {"absent": 0.0, "gap": x}) for x in ev["gaps"]})
        out["noise_p16"] = (16, {"absent": 0.0, "gap": g, "query_noise": noise})
        out["similar_p16"] = (16, {"absent": 0.0, "gap": g, "similarity": sim})
        out["noise_similar_p16"] = (16, {"absent": 0.0, "gap": g, "query_noise": noise, "similarity": sim})
        out.update({f"update_p{p}": (p, {"absent": 0.0, "gap": g, "overwrite": True}) for p in ev["update_pairs"]})
        for d in ev.get("update_distances", ()):  # CNRM-9: the two writes of the queried key are d writes apart
            out[f"update_p8_d{d}"] = (8, {"absent": 0.0, "gap": g, "overwrite": True, "overwrite_distance": d})
        out["absent_p8"] = (8, {"absent": 1.0, "gap": g})
        return out
    out = {f"p{p}": (p, {"absent": 0.0}) for p in ev["pairs"]}
    for s in ev["query_noise"]:
        out[f"noise{s}_p8"] = (8, {"absent": 0.0, "query_noise": s})
    out["similar_p8"] = (8, {"absent": 0.0, "similarity": ev["similarity"]})
    out[f"oldest_p{ev['position_pairs']}"] = (ev["position_pairs"], {"absent": 0.0, "position": 0})
    out[f"newest_p{ev['position_pairs']}"] = (ev["position_pairs"], {"absent": 0.0, "position": -1})
    out[f"absent_p{ev['absent_pairs']}"] = (ev["absent_pairs"], {"absent": 1.0})
    for p in ev.get("combined_pairs", ()):  # CNRM-0b: noisy query and similar keys, alone and together
        noise, sim = ev["query_noise"][0], ev["similarity"]
        out[f"noise{noise}_p{p}"] = (p, {"absent": 0.0, "query_noise": noise})
        out[f"similar_p{p}"] = (p, {"absent": 0.0, "similarity": sim})
        out[f"noise{noise}_similar_p{p}"] = (p, {"absent": 0.0, "query_noise": noise, "similarity": sim})
    return out


@torch.no_grad()
def evaluate(model, task, pairs, options, batches, batch_size, seed, device) -> tuple[float, float | None]:
    """Value accuracy, and age accuracy over the present queries (None without an age output)."""
    gen = torch.Generator().manual_seed(seed)
    correct = age_correct = age_total = 0
    model.eval()
    for _ in range(batches):
        keys, values, query, target, age = (t.to(device) for t in task.batch(batch_size, pairs, gen, **options))
        logits, age_logits = model(keys, values, query, options.get("gap", 0))
        correct += (logits.argmax(-1) == target).sum().item()
        if age_logits is not None:
            present = age >= 0
            age_correct += (age_logits.argmax(-1) == age)[present].sum().item()
            age_total += present.sum().item()
    model.train()
    return correct / (batches * batch_size), (age_correct / age_total if age_total else None)


def run_one(cfg, arm, seed, device, run_dir) -> dict:
    task = EpisodeTask(**{**cfg["task"], "train_pairs": tuple(cfg["task"]["train_pairs"])})
    tc = cfg["train"]
    set_seed(seed)
    model = EpisodeModel(arm, task.key_dim, task.num_values, cfg.get("state_dim", 64), cfg.get("age_classes")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    train_gen = torch.Generator().manual_seed(seed)
    record = {"arm": arm, "seed": seed, "lr": tc["lr"], "state_dim": model.state_dim, "params": sum(p.numel() for p in model.parameters()),
              "write_path_params": model.write_path_parameters()}
    train_time = 0.0
    for step in range(1, tc["steps"] + 1):
        pairs = task.sample_train_pairs(train_gen)
        options = task.sample_train_options(train_gen)
        keys, values, query, target, age = (t.to(device) for t in task.batch(tc["batch_size"], pairs, train_gen, **options))
        with Timer(device) as timer:
            logits, age_logits = model(keys, values, query, options.get("gap", 0))
            loss = F.cross_entropy(logits, target)
            if age_logits is not None and bool((age >= 0).any()):
                loss = loss + F.cross_entropy(age_logits, age, ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
        train_time += timer.elapsed
        if not math.isfinite(loss.item()):
            record.update(status="failed", reason=f"non-finite loss at step {step}")
            return record
        if step % tc["eval_every"] == 0 and step != tc["steps"]:
            acc, _ = evaluate(model, task, 8, {"absent": 0.0}, 2, tc["batch_size"], 10_000 + seed, device)
            print(json.dumps({"arm": arm, "seed": seed, "step": step, "train_loss": loss.item(), "p8": acc}), flush=True)
    with Timer(device) as eval_timer:
        final = {}
        for i, (name, (pairs, options)) in enumerate(cells(cfg["eval"]).items()):
            final[name], age_acc = evaluate(model, task, pairs, options, tc["eval_batches"], tc["batch_size"],
                                            20_000 + seed + 1000 * i, device)
            if age_acc is not None:
                final[f"age/{name}"] = age_acc
    torch.save(model.state_dict(), run_dir / f"{arm}_seed{seed}.pt")
    record.update(status="ok", final_eval=final, chance=1.0 / (task.num_values + 1), train_seconds=train_time,
                  train_steps=tc["steps"], eval_seconds=eval_timer.elapsed, peak_rss_bytes=peak_rss_bytes())
    return record


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "cnrm0.yaml"))
    p.add_argument("--arm", required=True, choices=KINDS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--state-dim", type=int, default=None, help="real numbers in the memory state (default 64)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key, value in (("steps", args.steps), ("lr", args.lr)):
        if value is not None:
            cfg["train"][key] = value
    if args.state_dim is not None:
        cfg["state_dim"] = args.state_dim
    device = resolve_device(args.device)
    run_dir = make_run_dir(ROOT / "outputs", "cnrm0" + (f"_{args.tag}" if args.tag else ""))
    meta = run_metadata(device, "fp32", cfg["seed"])
    meta.update(argv=sys.argv, arm=args.arm, seeds=args.seeds)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"run dir: {run_dir}", flush=True)
    results = []
    for seed in args.seeds:
        results.append(run_one(cfg, args.arm, seed, device, run_dir))
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))
        r = results[-1]
        print(r["arm"], r["seed"], r["status"], {k: round(v, 3) for k, v in r.get("final_eval", {}).items()}, flush=True)


if __name__ == "__main__":
    main()
