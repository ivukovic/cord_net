"""Phase 3.x comparison table across run directories (spec §14 Phase 3.x).

Reads results.json of each given run directory and reports, per model / memory mode /
interference: accuracy and loss per evaluation delay (mean +- SD over seeds, plus every
seed), convergence count (accuracy at the longest trained delay >= threshold),
parameters, training tok/s and evaluation seconds.

Usage:
    python experiments/compare_phase3x.py --runs outputs/A outputs/B ... --label A=chordnet ...
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

CONVERGED = 0.9


def mean_sd(vals):
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--names", nargs="*", default=[], help="display name per run dir, same order")
    p.add_argument("--out", default=None, help="write markdown here")
    args = p.parse_args()

    rows = []
    for i, run in enumerate(args.runs):
        cfg = json.loads((Path(run) / "config.json").read_text())
        trained_max = cfg["task"]["train_delay"][1]
        for r in json.loads((Path(run) / "results.json").read_text()):
            name = args.names[i] if i < len(args.names) else r.get("model", "chordnet")
            rows.append((name, trained_max, r))

    delays = sorted({int(d) for _, _, r in rows if r.get("status") == "ok" for d in r["final_eval"]})
    groups = {}
    for name, trained_max, r in rows:
        groups.setdefault((name, r["mode"], r["interfering"]), []).append((trained_max, r))

    head = " | ".join(f"@{d}" for d in delays)
    lines = [f"| model | memory | interfering | params | {head} | converged | train tok/s | eval s |",
             "|" + "---|" * (7 + len(delays) - 1)]
    detail = ["", "Per seed (accuracy at each delay):", ""]
    for (name, mode, inter), runs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        ok = [r for _, r in runs if r.get("status") == "ok"]
        failed = len(runs) - len(ok)
        if not ok:
            lines.append(f"| {name} | {mode} | {inter} | - | " + " | ".join("-" for _ in delays) + f" | 0/{len(runs)} | - | - |")
            continue
        trained_max = runs[0][0]
        cells = []
        for d in delays:
            m, sd = mean_sd([r["final_eval"][str(d)]["accuracy"] for r in ok])
            cells.append(f"{m:.3f} +- {sd:.3f}")
        conv = sum(r["final_eval"][str(trained_max)]["accuracy"] >= CONVERGED for r in ok)
        tps = statistics.fmean(r["train_tokens_per_second"] for r in ok)
        ev = statistics.fmean(r["eval_seconds"] for r in ok)
        params = ok[0]["params"]["total"]
        lines.append(f"| {name} | {mode} | {inter} | {params} | " + " | ".join(cells)
                     + f" | {conv}/{len(runs)}{' (' + str(failed) + ' failed)' if failed else ''} | {tps:.0f} | {ev:.1f} |")
        for r in sorted(ok, key=lambda r: r["seed"]):
            accs = " ".join(f"{r['final_eval'][str(d)]['accuracy']:.3f}" for d in delays)
            detail.append(f"- {name} / {mode} / interfering {inter} / seed {r['seed']}: {accs}")
    notes = [f"", f"Mean +- SD over seeds. Converged: accuracy >= {CONVERGED} at the longest trained delay. "
             "Chance 1/16 = 0.0625. Delays above the trained maximum are untrained."]
    text = "\n".join(lines + notes + detail) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
