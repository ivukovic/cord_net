"""W0: capacity of wave records and plain vectors under white noise.

Pre-registered in docs/WAVY.md. Run from the project root:
    python -m experiments.w0_noise
"""

import json
import math
import pathlib

import torch

from wavy.records import RECORDS, accuracy

DIM = 512
SYMBOLS = 16
PAIRS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
SNR_DB = (20, 10, 5, 0, -5, -10)
THRESHOLD = 0.99


def reliable_pairs(row):
    """Largest load with accuracy at least THRESHOLD at it and at every smaller load."""
    best = 0
    for pairs in PAIRS:
        if row[str(pairs)] is None or row[str(pairs)] < THRESHOLD:
            break
        best = pairs
    return best


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bits = math.log2(SYMBOLS)
    result = {"dim": DIM, "symbols": SYMBOLS, "device": device, "accuracy": {}, "c99": {}, "shannon": {}}
    for s, snr in enumerate(SNR_DB):
        sigma = 10 ** (-snr / 20)
        result["shannon"][str(snr)] = 0.5 * math.log2(1 + 1 / sigma**2)
        for r, name in enumerate(RECORDS):
            row = {
                str(pairs): accuracy(
                    name, pairs, sigma, dim=DIM, symbols=SYMBOLS, seed=1000 * s + 100 * r + p, device=device
                )
                for p, pairs in enumerate(PAIRS)
            }
            result["accuracy"].setdefault(name, {})[str(snr)] = row
            result["c99"].setdefault(name, {})[str(snr)] = reliable_pairs(row) * bits / DIM

    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    (out / "w0.json").write_text(json.dumps(result, indent=1))

    lines = ["C99, bits per real dimension (accuracy >= 0.99)", ""]
    lines.append("snr_db   " + "".join(f"{name:>11}" for name in RECORDS) + f"{'shannon':>11}")
    for snr in SNR_DB:
        cells = "".join(f"{result['c99'][name][str(snr)]:>11.4f}" for name in RECORDS)
        lines.append(f"{snr:>6}   {cells}{result['shannon'][str(snr)]:>11.4f}")
    for name in RECORDS:
        lines += ["", f"accuracy, {name}", "snr_db " + "".join(f"{pairs:>7}" for pairs in PAIRS)]
        for snr in SNR_DB:
            row = result["accuracy"][name][str(snr)]
            cells = "".join("      -" if row[str(p)] is None else f"{row[str(p)]:>7.3f}" for p in PAIRS)
            lines.append(f"{snr:>6} {cells}")
    text = "\n".join(lines)
    (out / "w0.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
