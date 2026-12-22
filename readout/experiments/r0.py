"""R0: does a new linear readout recover the answer at untrained lengths?

Pre-registered in docs/READOUT.md. Run from the readout folder:
    python -m experiments.r0            # tuning, main run, analysis (resumes if stopped)
    python -m experiments.r0 --analyse  # analysis of stored results only
    python -m experiments.r0 --smoke    # short check of the whole path
"""

import argparse
import json
import pathlib
import statistics

import torch

from readout.core import MODELS, TASKS, evaluate, make, states, train

RATES = (0.0003, 0.001, 0.003)
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145}


def load(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def tune(out, device, steps, seeds):
    path = out / "tuning.json"
    table = load(path, {})
    for kind in MODELS:
        for task in TASKS:
            cell = f"{kind}_{task}"
            if cell in table:
                continue
            tried = {}
            for lr in RATES:
                accs, losses = [], []
                for seed in seeds:
                    model = make(kind, task, seed, device)
                    losses.append(train(model, task, lr, seed, steps=steps))
                    _, pred, y = states(model, task, 32, 2000, seed)
                    accs.append((pred == y).float().mean().item())
                tried[str(lr)] = {"acc": statistics.mean(accs), "loss": statistics.mean(losses)}
            best = max(v["acc"] for v in tried.values())
            near = {lr: v for lr, v in tried.items() if v["acc"] >= best - 0.005}
            table[cell] = {"lr": float(min(near, key=lambda lr: near[lr]["loss"])), "tried": tried}
            path.write_text(json.dumps(table, indent=1))
            print(cell, "lr", table[cell]["lr"], flush=True)
    return table


def run(out, device, steps, seeds, table):
    for kind in MODELS:
        for task in TASKS:
            cell = f"{kind}_{task}"
            path = out / f"{cell}.json"
            done = load(path, {})
            for seed in seeds:
                if str(seed) in done:
                    continue
                model = make(kind, task, seed, device)
                loss = train(model, task, table[cell]["lr"], seed, steps=steps)
                control = make(kind, task, seed + 10000, device)
                done[str(seed)] = {"loss": loss, **evaluate(model, control, task, seed)}
                path.write_text(json.dumps(done, indent=1))
                row = done[str(seed)]
                print(cell, seed, "model", row["model"], "pooled", row["pooled"], flush=True)


def interval(values):
    mean = statistics.mean(values)
    half = T95[len(values)] * statistics.stdev(values) / len(values) ** 0.5
    return mean, mean - half, mean + half


def analyse(out, need=10):
    lines, verdict = [], {}
    for task in TASKS:
        informative = explained = 0
        for kind in MODELS:
            rows = load(out / f"{kind}_{task}.json", {})
            kept = [r for r in rows.values() if r["model"]["32"] >= 0.95]
            name = f"{kind:>11} {task:<7}"
            if len(kept) < need:
                lines.append(f"{name} did not learn ({len(kept)} of {len(rows)} seeds reach 0.95)")
                continue

            def mean(key, n):
                return statistics.mean(r[key][n] for r in kept)

            drop = mean("model", "32") - mean("model", "256")
            gain, low, high = interval([r["pooled"]["256"] - r["model"]["256"] for r in kept])
            over_control = mean("pooled", "256") - mean("control", "256")
            reach, reach_low, reach_high = interval([r["transfer"] - r["model"]["256"] for r in kept])
            is_informative = drop >= 0.10
            holds = is_informative and gain >= 0.10 and low > 0 and over_control >= 0.10
            informative += is_informative
            explained += holds
            lines.append(
                f"{name} seeds {len(kept):>2} | "
                + " ".join(
                    f"{key} " + "/".join(f"{mean(key, n):.3f}" for n in ("32", "64", "128", "256"))
                    for key in ("model", "probe", "pooled", "control")
                )
            )
            lines.append(
                f"{'':>19} drop {drop:+.3f} | pooled-model@256 {gain:+.3f} [{low:+.3f}, {high:+.3f}]"
                f" | pooled-control@256 {over_control:+.3f}"
                f" | transfer-model@256 {reach:+.3f} [{reach_low:+.3f}, {reach_high:+.3f}]"
                f" | gap closed {gain / drop if is_informative else float('nan'):.2f}"
                f" | informative {bool(is_informative)} explains {bool(holds)}"
            )
        verdict[task] = (informative, explained)
        lines.append(f"task {task}: informative cells {informative}, readout explains {explained}")
    yes = sum(1 for i, e in verdict.values() if i and e > i / 2)
    with_cells = sum(1 for i, _ in verdict.values() if i)
    reading = "supported" if yes >= 2 else "not supported" if with_cells >= 2 else "inconclusive"
    lines.append(f"primary reading: {reading} (tasks saying yes: {yes}, tasks with informative cells: {with_cells})")
    text = "\n".join(lines)
    (out / "analysis.txt").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--analyse", action="store_true")
    args = parser.parse_args()
    out = pathlib.Path("results") / ("smoke" if args.smoke else "r0")
    out.mkdir(parents=True, exist_ok=True)
    if not args.analyse:
        if not torch.cuda.is_available() and not args.smoke:
            raise SystemExit("R0 runs on the GPU only.")
        torch.set_num_threads(1)  # the work is on the GPU; keep the processor free
        device = "cuda" if torch.cuda.is_available() else "cpu"
        steps, seeds, tuning = (200, range(2), (100,)) if args.smoke else (4000, range(15), (100, 101))
        run(out, device, steps, seeds, tune(out, device, steps, tuning))
    analyse(out, need=1 if args.smoke else 10)


if __name__ == "__main__":
    main()
