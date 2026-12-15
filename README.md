# ChordNet

ChordNet is an experimental neural architecture inspired by sound and vibration. Instead of a
standard hidden state it uses a bank of damped oscillators with learned frequencies, resonance and
coupling, plus a selective memory. It is benchmarked on memory tasks against GRU, Transformer and
oscillator-SSM baselines, with ablations and paired multi-seed statistics.

> Research prototype. Results below are what the experiments measured, including negative ones.
> The governing specification and full result log is [`docs/CHORDNET.md`](docs/CHORDNET.md).

## How it works

Per token $t$:

1. Embed the token and project it to a drive $u_t$.
2. Integrate $N$ damped oscillators (Euler-Cromer, 16 substeps):
   $a = s \odot \tanh(u_t) - 2Z\Omega v - \Omega^2 x - \kappa L_t x$.
   $L_t$ is a Laplacian built from a harmonic resonance matrix gated by a low-rank, input-dependent gate.
3. Normalise amplitudes ($\hat x, \hat v$) with an EMA.
4. Pair-feature map: amplitude $\hat x_i \hat x_j$ and phase $\hat x_i \hat v_j - \hat x_j \hat v_i$ terms.
5. Selective memory $m$ with write / erase / read gates.
6. Decoder: LayerNorm of pair features plus gated memory read, then logits.

Stability is checked on the coupled system (frequency cap, spectral radius of the Euler-Cromer update).

## Status (2026-12-14)

| Question | Finding |
|---|---|
| Does memory $m$ carry the key? (Phase 2) | Yes. Resetting $m$ before the query drops accuracy to chance; linear probes read the key from $m$. |
| ChordNet vs baselines, marked delayed recall (Phase 3.x) | GRU and Transformer beat ChordNet (1.00 up to delay 1000) and run 3-20x faster. ChordNet beats the oscillator SSM. |
| Do resonance and coupling help? | Not measurably: $\kappa=0$ matches full ChordNet on both tasks. |
| Multi-pair associative recall (Experiment B) | Recurrent models are near-tied in distribution and all collapse on held-out key-value combinations. |
| Oscillator transport vs a GRU cell in the same pipeline (Phase 3.z, 15 seeds) | Oscillators win by a small, reproducible margin: +0.031 [+0.015, +0.047] at 8 pairs, at ~5x lower throughput. |
| Where does that margin come from? | The in-distribution gain needs learned frequencies. The held-out gain survives fixed frequencies, so it comes from the bank structure. |
| What in the bank structure? | Per-mode $\omega^2$ excitation scaling. With one constant scale instead (same mean drive), the bank falls far below the GRU cell (P8 0.28 vs 0.52, 15/15 seeds). |
| Is it the balanced per-mode response? (equal-response control, pre-registered) | Yes. Scales calibrated so every mode has the same response at init match $\omega^2$ (held-out P2 diff +0.027 [-0.029, +0.084]; P8 +0.004 [-0.013, +0.022]) and beat the constant scale 15/15. The advantage is a normalisation property, not resonant computation. Isolation phase closed. |
| Initial balance only, or fixed scales throughout? | Neither: scales that start calibrated and are then learned beat fixed calibrated scales (held-out P2 +0.106 [+0.066, +0.146], P8 +0.087, 15/15). Training shrinks every scale about 5x. |

## Layout

```
src/chordnet/     model, oscillator bank, resonance, coupling, pair features, memory, decoder, baselines, data
experiments/      delayed_recall.py, assoc_recall.py, state_ablation.py, linear_probe.py, compare_phase3x.py
configs/          small.yaml (delayed recall), assoc.yaml (associative recall)
tests/            pytest suite
docs/CHORDNET.md  specification, phase gates, all results, open issues (Part B)
docs/CHANGELOG.md change log
docs/archive/     superseded specifications
```

## Quick start

```bash
python -m venv .venv
.venv/Scripts/pip install -e .[dev]      # Linux/macOS: .venv/bin/pip
python -m pytest -q

# delayed recall, ChordNet vs a baseline
python experiments/delayed_recall.py --modes full --interfering 0 4 --seeds 0 1 2 --device cpu
python experiments/delayed_recall.py --model gru --modes disabled --seeds 0 1 2 --device cpu

# associative recall (Experiment B)
python experiments/assoc_recall.py --model chordnet --modes full --seeds 0 1 2 --device cpu
python experiments/assoc_recall.py --model chordnet_rnn --modes full --seeds 0 1 2 --device cpu

# config overrides, e.g. ablations
python experiments/assoc_recall.py --set oscillator.kappa=0 oscillator.learn_omega=false --seeds 0
```

Models: `chordnet`, `chordnet_rnn` (GRU transport control), `gru`, `ossm`, `transformer`.
Baselines are parameter-matched within ±10%. At N=32, CPU FP32 is faster than GPU. Set
`OMP_NUM_THREADS` when running several processes in parallel.

## Method rules

- Phases are gated. The spec changes first, then code, config and tests together.
- Endpoints are pre-registered before runs. Paired t-intervals are computed over seeds.
- No result is attributed to a component without an ablation.
