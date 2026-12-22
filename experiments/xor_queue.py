"""File-based job queue so CPU and GPU workers share one list of training runs (spec §12.4, B3).

Each job is one (arm, seed) run of experiments/xor_recall.py (or of --script, e.g. assoc_recall.py). A worker claims the first pending job
its arms allow by an atomic rename, runs it with its own device and thread count, and moves it to
done/ or failed/. Workers stop when nothing they may run is left.

Usage:
    python experiments/xor_queue.py init --queue outputs/q_b3 --config configs/xor_long.yaml \
        --tag b3 --seeds 0-14
    python experiments/xor_queue.py work --queue outputs/q_b3 --device cpu --arms A R --threads 15
    python experiments/xor_queue.py work --queue outputs/q_b3 --device cuda --arms R --threads 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARMS = {
    # arm A: calibrated_global excitation, fixed omega, no scale decay
    "A": ["--model", "chordnet", "--modes", "full", "--set",
          "oscillator.excitation_scaling=calibrated_global", "oscillator.learn_omega=false",
          "oscillator.scale_decay=false"],
    # arm R: GRU-cell transport in the same pipeline
    "R": ["--model", "chordnet_rnn", "--modes", "full"],
}
# A0 / R0: the same arms with the memory disabled (spec B3d)
ARMS["A0"] = [("disabled" if a == "full" else a) for a in ARMS["A"]]
ARMS["R0"] = [("disabled" if a == "full" else a) for a in ARMS["R"]]
# W / Q: hybrids with both transports, oscillators on the memory write / read path (spec B5)
ARMS["W"] = ["--model", "chordnet_osc_write", *ARMS["A"][2:]]
ARMS["Q"] = ["--model", "chordnet_osc_read", *ARMS["A"][2:]]
# G2 / O2: two independent transports of one kind, first writes, second reads (spec B6)
ARMS["G2"] = ["--model", "chordnet_gru_gru", "--modes", "full"]
ARMS["O2"] = ["--model", "chordnet_osc_osc", *ARMS["A"][2:]]
# WK0 / WW: arm W without coupling, or with learned omega (spec B7, B8)
ARMS["WK0"] = [*ARMS["W"], "oscillator.kappa=0"]
ARMS["WW"] = [("oscillator.learn_omega=true" if a == "oscillator.learn_omega=false" else a) for a in ARMS["W"]]
# WKA: WK0 with amplitude-only pair features on the writer (spec B10)
ARMS["WKA"] = [*ARMS["WK0"], "pair_features.writer_features=amplitude"]
# WKH / WKP: WK0 with full pair features on every other pair, or phase-only, on the writer; both have
# the writer projection size of WKA (spec B11)
ARMS["WKH"] = [*ARMS["WK0"], "pair_features.writer_features=full_half"]
ARMS["WKP"] = [*ARMS["WK0"], "pair_features.writer_features=phase"]
# G2N: G2 whose writer projects [x_hat; v_hat] linearly, no pair products; G2B: G2 with the auxiliary
# pair-identity loss on c_write, weight 0.1 (spec B13; assoc_recall.py only)
ARMS["G2N"] = [*ARMS["G2"], "--set", "pair_features.writer_features=none"]
ARMS["G2B"] = [*ARMS["G2"], "--aux-bind", "0.1"]
# G2V / G2V3: G2B with the auxiliary loss on the value token instead of SEP, weight 0.1 / 0.03 (spec B14)
ARMS["G2V"] = [*ARMS["G2"], "--aux-bind", "0.1", "--aux-bind-pos", "value"]
ARMS["G2V3"] = [*ARMS["G2"], "--aux-bind", "0.03", "--aux-bind-pos", "value"]
# G2G2: G2 with c_write x 2 where the memory's write, erase and candidate gates read it (spec B18)
ARMS["G2G2"] = [*ARMS["G2"], "--set", "memory.write_input_gain=2.0"]
# G2DIV: G2 with the write-diversity loss on the memory candidate at SEP, lambda calibrated once (spec B20)
ARMS["G2DIV"] = [*ARMS["G2"], "--aux-div", "0.474"]
# WK0B: WK0 with the auxiliary pair-identity loss on c_write at SEP, weight 0.1, as G2B (spec B21)
ARMS["WK0B"] = [*ARMS["WK0"][:2], "--aux-bind", "0.1", *ARMS["WK0"][2:]]
# BG / BGM / BT: stand-alone baselines sized to the two-transport model (245 325 parameters): one GRU
# layer without and with the selective memory, causal Transformer (spec B24; assoc_recall.py only)
ARMS["BG"] = ["--model", "gru", "--modes", "disabled", "--param-target", "245325"]
ARMS["BGM"] = ["--model", "gru", "--modes", "full", "--param-target", "245325"]
ARMS["BT"] = ["--model", "transformer", "--modes", "disabled", "--param-target", "245325"]
# PC1 / PC0: ChordNet with coupling and resonance, and without (kappa = 0); PG / PT: stand-alone GRU and
# causal Transformer of the same size (spec B25; phase_pairs.py only)
ARMS["PC1"] = ["--model", "chordnet", "--modes", "full", "--set", "oscillator.excitation_scaling=calibrated_global",
               "oscillator.scale_decay=false"]
ARMS["PC0"] = [*ARMS["PC1"], "oscillator.kappa=0"]
ARMS["PG"] = ["--model", "gru", "--modes", "disabled"]
ARMS["PT"] = ["--model", "transformer", "--modes", "disabled"]
# MR / MP / MV / MG / MA: CNRM-0 memories: resonant trace, real product binding, plain vector, gated
# (SelectiveMemory), attention reference (spec §14 Phase 3.y; cnrm0.py only)
ARMS.update({"MR": ["--arm", "resonant"], "MP": ["--arm", "product"], "MV": ["--arm", "vector"],
             "MG": ["--arm", "gated"], "MA": ["--arm", "attention"]})
# MR128 ... MP512: resonant and product memory with a larger state (spec CNRM-0c)
for _kind, _name in (("resonant", "MR"), ("product", "MP")):
    for _size in (128, 256, 512):
        ARMS[f"{_name}{_size}"] = ["--arm", _kind, "--state-dim", str(_size)]
# G2R512 ... G2P128: the two-GRU model G2 with a resonant or product trace memory (spec CNRM-2)
for _kind, _name in (("resonant", "G2R"), ("product", "G2P")):
    for _size in (512, 128):
        ARMS[f"{_name}{_size}"] = [*ARMS["G2"], "--set", f"memory.kind={_kind}", f"memory.dim={_size}"]
ARMS["MT512"] = ["--arm", "rotating", "--state-dim", "512"]  # rotating resonant trace (spec CNRM-1)
ARMS["MD512"] = ["--arm", "derotated", "--state-dim", "512"]  # two-stage read of the rotating trace (spec CNRM-7)
ARMS["MK512"] = ["--arm", "decaying", "--state-dim", "512"]  # static trace with learned fading (spec CNRM-8)
ARMS["MS512"] = ["--arm", "split", "--state-dim", "512"]  # half static, half rotating (spec CNRM-7)
ORDER = {**{f"{n}{s}": 1 for n in ("G2R", "G2P") for s in (512, 128)}, "MT512": 0, "MD512": 0, "MK512": 0, "MS512": 0, **{f"{n}{s}": 0 for n in ("MR", "MP") for s in (128, 256, 512)}, "MR": 0, "MP": 0, "MV": 0, "MG": 0, "MA": 0, "PC1": 0, "PC0": 0, "PG": 1, "PT": 1, "BG": 1, "BGM": 1, "BT": 1, "WK0B": 0, "G2DIV": 1, "G2G2": 1, "G2V": 1, "G2V3": 1, "G2N": 1, "G2B": 1, "A": 0, "R": 1, "A0": 0, "R0": 1, "W": 0, "Q": 0, "O2": 0, "G2": 1, "WK0": 0, "WW": 0, "WKA": 0, "WKH": 0, "WKP": 0}  # A first: its runs are the longest


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def init(args) -> None:
    q = Path(args.queue)
    for sub in ("pending", "running", "done", "failed", "logs", "locks"):
        (q / sub).mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        for seed in parse_seeds(args.seeds):
            name = f"{ORDER[arm]}_{arm}_seed{seed:03d}.json"
            job = {"arm": arm, "seed": seed, "script": args.script, "argv": ["--config", args.config, *args.extra, *ARMS[arm],
                                                       "--seeds", str(seed),
                                                       "--tag", f"{args.tag}_{arm}_seed{seed}"]}
            (q / "pending" / name).write_text(json.dumps(job))
    print(f"{len(list((q / 'pending').iterdir()))} jobs pending in {q}")


def claim(q: Path, arms: list[str]) -> Path | None:
    for job in sorted((q / "pending").glob("*.json")):
        if job.name.split("_")[1] not in arms:
            continue
        target = q / "running" / job.name
        try:  # exclusive lock file first: on Windows two racing renames were both seen to "succeed"
            os.close(os.open(q / "locks" / job.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            os.rename(job, target)
        except OSError:
            continue
        return target
    return None


def work(args) -> None:
    q = Path(args.queue)
    (q / "locks").mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               PYTHONPATH=str(ROOT / "src"))
    if args.device == "cpu":
        # the optimizer's accelerator check opens a CUDA context even in a CPU run; many CPU workers
        # at once then fail with "CUDA device busy or unavailable"
        env["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value does not hide the device on this platform
    while (job := claim(q, args.arms)) is not None:
        for attempt in range(20):  # Windows can briefly lock a file that was just renamed
            try:
                spec = json.loads(job.read_text())
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.5)
        log = q / "logs" / f"{job.stem}_{args.device}.log"
        cmd = [sys.executable, str(ROOT / "experiments" / spec.get("script", "xor_recall.py")), *spec["argv"],
               "--device", args.device]
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        spec.update(device=args.device, returncode=rc, seconds=round(time.time() - t0, 1))
        job.write_text(json.dumps(spec))
        os.rename(job, q / ("done" if rc == 0 else "failed") / job.name)
        print(f"{job.stem} on {args.device}: rc={rc} {spec['seconds']} s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("init")
    pi.add_argument("--queue", required=True)
    pi.add_argument("--config", required=True)
    pi.add_argument("--tag", required=True)
    pi.add_argument("--seeds", required=True, help="e.g. 0-14 or 0,3,5-7")
    pi.add_argument("--arms", nargs="+", default=["A", "R"], choices=sorted(ARMS))
    pi.add_argument("--script", default="xor_recall.py", choices=("xor_recall.py", "assoc_recall.py", "phase_pairs.py", "cnrm0.py"))
    pi.add_argument("--extra", default="", type=str.split,
                    help='extra arguments for every job, one quoted string, e.g. "--lr 0.001"')
    pw = sub.add_parser("work")
    pw.add_argument("--queue", required=True)
    pw.add_argument("--device", required=True, choices=("cpu", "cuda"))
    pw.add_argument("--arms", nargs="+", required=True, choices=sorted(ARMS))
    pw.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    init(args) if args.cmd == "init" else work(args)


if __name__ == "__main__":
    main()
