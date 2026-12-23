# ChordNet

ChordNet is an experimental neural architecture inspired by sound and vibration. Instead of a
standard hidden state it uses a bank of damped oscillators with learned frequencies, resonance and
coupling, plus a selective memory. It is benchmarked on memory tasks against GRU, Transformer and
oscillator-SSM baselines, with ablations and paired multi-seed statistics.

> **Project closed on 2026-12-22.** No advantage of oscillatory computation or of a resonant or
> wave record over standard methods was shown in the tested tasks.
>
> **Start here:** [`docs/SUMMARY.md`](docs/SUMMARY.md) tells the whole experiment in order, from the
> idea to the close, in plain language. The short version is under [Conclusion](#conclusion).
>
> Research prototype. Results below are what the experiments measured, including negative ones.
> The governing specification and full result log is [`docs/CHORDNET.md`](docs/CHORDNET.md).

## Research journey

<p align="center"><img src="docs/img/research-journey.svg" alt="ChordNet research journey: foundations, what helps the oscillators, the temporal XOR task, why it fails at length, training on long padding, next step" width="880"></p>

In-distribution accuracy at 8 key-value pairs (associative recall, 15 seeds, mean). Same bank
and pipeline throughout; only the excitation scaling and the transport differ.

```mermaid
xychart-beta
    title "Accuracy at 8 pairs, gap 10 (chance 0.0625)"
    x-axis ["const fixed", "const learned", "GRU cell", "calib fixed", "w2 fixed", "w2 learned", "calib per-mode", "calib x0.15", "calib global"]
    y-axis "accuracy" 0 --> 0.7
    bar [0.277, 0.449, 0.523, 0.525, 0.529, 0.553, 0.602, 0.611, 0.627]
```

`calib global` (balanced scales times one learned gain) is the best arm so far. `calib per-mode`
learns every scale separately; `calib x0.15` uses a fixed gain of 0.15. Against the GRU cell in
the same pipeline, `calib global` wins by +0.104 at 8 pairs and +0.179 on held-out pairs (paired,
15 seeds), at about 5x lower throughput.

Temporal XOR (two bits separated by distractors, answer their XOR; training saw at most 8
distractors per segment). Solid lines: the models. Dashed: one linear probe on the final state,
fitted on all lengths together.

<p align="center"><img src="docs/img/xor-padding.svg" alt="Temporal XOR accuracy vs padding: oscillators 1.00, 0.94, 0.83, 0.61; GRU cell 1.00, 0.69, 0.52, 0.52; pooled probes stay at 0.94-1.00 for both" width="880"></p>

The oscillators degrade more slowly than the GRU cell, but both still hold the answer in their
state: the failure at length is a readout trained on short padding, not lost information.

When both are trained on long padding (curriculum up to 32 distractors per segment, 15 seeds),
the advantage does not survive: the two are equal up to about twice the trained length, and at
four times the trained length the GRU cell is better (0.71 vs 0.53). With the memory switched off
the GRU cell still learns in 15 of 15 seeds; the oscillators learn in 3 of 15. On this task the
oscillators do not carry the information on their own.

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

## Results (final, 2026-12-22)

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
| Per-mode adaptation or one global gain? | One global gain is enough. Per-mode vs global: held-out P2 -0.001 [-0.073, +0.072]; P8 -0.025 [-0.047, -0.003] (global slightly better). The gain settles at 0.15 in every seed: the default drive is ~6.7x too strong. |
| Fixed gain 0.15 or learned gain? | In distribution a fixed 0.15 gain does as well; held-out P2 needs the learned gain (+0.080 [+0.023, +0.137]). |
| Best variant vs the GRU cell (same pipeline, 15 seeds) | Oscillators win clearly: P8 +0.104 [+0.081, +0.127] 15/15; held-out P2 +0.179 [+0.123, +0.235] 14/15. Still ~5x slower. One task only so far. |
| Second task: temporal XOR with distractors (15 seeds) | All arms perfect at trained gaps (≤ 8). On longer gaps the learned-gain oscillators hold the bits longer than the GRU cell: gap 32 +0.250 [+0.158, +0.342] 14/15 (new seeds 5-14 alone +0.254), gap 64 +0.208 [+0.115, +0.301] 13/15. Learned gain settles at 0.27-0.63 here (0.15 on recall); fixed 0.15 was weaker at gap 64 (5 seeds). |
| Temporal XOR, unequal gaps (15 seeds) | Gaps before / between / after the bits differ, e.g. (16, 32, 64): oscillators 0.89-0.97, GRU cell 0.54-0.75; mean advantage +0.307 [+0.236, +0.377], 15/15. Retrained runs reproduce earlier numbers exactly. |
| What limits the length (saved weights, no retraining) | Holding the bit is not the problem: with no padding, oscillators hold it through 96 distractors at 0.94 (GRU cell 0.82). Accuracy drops with distractors before the first bit and after the second (padding 96 each side: 0.61 vs 0.52). |
| Is the information lost? (linear probes, saved weights) | No. Where the model is near chance, a simple probe still reads both bits and their XOR from the final state at 0.93-1.00, in both arms. The state drifts with padding length away from what the readout was trained on. In the oscillator model the answer is stored in the memory, not in the oscillators. |
| One readout for all lengths? (pooled probe) | Yes. One linear readout fitted on all lengths together solves XOR at every length in both arms (0.94-1.00). The length failure comes from a readout trained only on short padding. The advantage of the oscillators at long lengths therefore reflects a readout that stays valid over a wider range, not better storage. |
| Training on long padding from the start (B3, 15 seeds) | Fails in both arms: 14 of 15 seeds stay at chance even at short gaps. No comparison is drawn. |
| Training on long padding with a curriculum (B3c, 15 seeds) | Padding grows 8, 16, 32 during training; all seeds learn in both arms. The oscillator advantage is gone: gap 64 +0.069 [-0.052, +0.191], gap 128 (4x trained, primary) **-0.178 [-0.334, -0.021]**, oscillators above the GRU cell in 3/15. Oscillators fall to chance at 128 (0.53), GRU cell 0.71. A probe still reads the answer at every length in both arms; in the oscillator model from the memory, only weakly (0.59-0.74) from the oscillators. |
| Transport without memory (B3d, 15 seeds) | Memory switched off, same curriculum. GRU cell: 15/15 seeds learn, same accuracy as with memory. Oscillators: 3/15 learn; gap 32 **-0.411 [-0.529, -0.293]** against the GRU cell, 0/15. In the seeds that fail, the first bit cannot be read from the oscillator state after 32 distractors. The oscillator pipeline works through the memory; the GRU cell does not need it. |
| Associative recall 2 x 2, transport x memory (B4, 15 seeds) | With memory the oscillators still beat the GRU cell: P8 +0.093 [+0.073, +0.113] 15/15 (replicates +0.104). Without memory they fall far below it: P8 **-0.355 [-0.367, -0.342]**, 0/15, and miss even one stored pair (0.68). The GRU cell without memory matches itself with memory in distribution. The advantage is an interaction of the oscillator transport with the memory, not storage in the oscillators. |
| Writer or reader? (B5-B6, two-transport hybrids, 15 seeds) | The oscillator transport is the better writer into $m$ and the worse reader. Oscillator writer + GRU reader vs two GRU cells: P8 +0.119, 15/15 (write effect +0.183, read effect -0.195). |
| Does the writer need coupling, resonance, learned frequencies? (B7-B8) | No: coupling off ($\kappa=0$) stays within ±0.03 in distribution; learned frequencies add nothing measurable. |
| Which pair features? (B10-B11, matched projection size) | Displacement products alone keep ~70% of the advantage. At equal size the phase terms add to it: half-and-half vs displacement-only +0.050 [+0.019, +0.082] 13/15; phase-only +0.045. Not a capacity effect. |
| Second task (B9, temporal XOR) | Oscillator writer does not differ from two GRU cells (wide intervals). Advantage shown on one task only. |
| What does the writer store? (B12, linear probes, 15 seeds per arm) | The key-value pair can be read from $m$ about twice as well with the oscillator writer: +0.262 [+0.229, +0.296] vs two GRU cells, 15/15. The writer's state holds the key x value conjunction in both arms (~1.0); the GRU loses part of it in the projection into the write vector (0.81 vs 0.97-0.99). Phase vs displacement-only on the probe: intervals include 0. Cost: the oscillator writer is 1.8-2.9x slower per token with the substep loop; an opt-in closed-form integrator for the uncoupled bank (`oscillator.integrator=closed_form`) brings it to the speed of the GRU writer (56 vs 58 ms per step), same predictions on all trained checkpoints. |
| Can a GRU writer be taught the same? (B13-B21) | Mostly. A pair-identity loss on the write features at the separator recovers 87% of the recall-probe gap (B13); the same loss lifts the oscillator writer too, which stays ahead (+0.135, B21). Not explained by products, norm, gate timing or decorrelation (B13-B20); the difference is in the content of the write (B19). |
| Does it show in what the model answers? (B22-B23, stored checkpoints) | The oscillator writer's lead over the supervised GRU writer is about 0.05 at the trained condition and under more pairs or a longer gap; primary contrast inconclusive against a 0.03 margin. Swapping the memory at the answer token lowers accuracy in every model: all use the memory, none relies on it alone. |
| Against stand-alone models of equal size (B24, 15 seeds, learning rate tuned per model) | Better than a plain GRU in every cell (P16 +0.109 [+0.092, +0.125], 15/15). A causal Transformer is far ahead at the trained condition (0.984 against 0.687) and is the only model that answers unseen key-value pairs (0.94-0.98); with twice the trained pairs, beyond its trained positions, the two are level (-0.030 [-0.085, +0.026]). The Transformer is also faster. On this task ChordNet is a better recurrent model than a GRU, not a competitor to attention. |
| Second task, real-valued signals: which pair of four channels is harmonically phase-locked (B25, 15 seeds, tuned) | ChordNet with coupling and resonance is not above a GRU (-0.039 [-0.106, +0.028]) and 14x slower; coupling adds nothing ($\kappa=1$ vs $\kappa=0$: -0.034 [-0.100, +0.032]). The uncoupled bank equals the GRU at the trained condition, is more robust to noise (+0.066) and worse at unseen frequencies (-0.080). The Transformer is weakest here (0.785 vs 0.962). No support so far for computation through coupled resonant oscillators. |
| Is a *record* through resonance better than a vector of the same size? (CNRM-0, pure memory test, 15 seeds, tuned) | A resonant trace (key = phases, value = amplitudes, pairs superposed on 32 resonators) stores 16 key-value pairs at 0.534; a plain vector memory and the model's gated memory of the same 64 state values never learn the binding (0.178, 0.118). A real-valued product memory does as well (0.539), so the gain is multiplicative binding, not phase. The phase code addresses sharply: it keeps similar keys apart (0.830 against 0.362 and 0.009 for attention) and fails on a noisy cue (0.056 against 0.712 and 0.970). Attention over all stored pairs: 0.985. |
| The resonant record as the memory of a sequence model (CNRM-2, associative recall of B24, 15 seeds, tuned) | Replacing the gated vector memory of the two-GRU model by a static resonant trace (512 state values) lifts accuracy at the trained condition from 0.575 to **0.999** (+0.424 [+0.412, +0.435], 15/15; 0.983 at matched parameter count). It answers unseen key-value pairs (0.95-1.00) and extrapolates to twice the trained pairs (0.894; Transformer 0.448); at the trained condition it equals the Transformer (0.984). A real-valued product memory gives most of the gain at the trained condition (0.923), not on unseen pairs (0.286). Weak point: a gap five times the trained one (0.643; Transformer 0.845). Letting the resonators turn after a write adds the age of a record but costs retrieval (CNRM-1). One synthetic task. |
| Does it transfer, and why the long-gap weakness? (CNRM-3 to CNRM-5) | On temporal XOR the resonant record gives no gain at the longest gap (-0.041 [-0.133, +0.052]); it is the most accurate up to three times the trained gap. The long-gap weakness is the reader's phases drifting after an untrained number of distractors (agreement 0.605 against 1.000 for the product memory; correlation with the loss -0.80), not writes during the gap (+0.015). Trained with gaps up to 50 the parameter-matched model answers 0.982 at gap 50 (was 0.598) at no cost elsewhere; at gap 100 the loss returns (0.681). |
| Can the record carry time without paying in retrieval? (CNRM-7; literature check before it) | The static resonant record is the mechanism of earlier work (Associative LSTM, 2016); a record that carries time was not found in a limited search. Turning the read back by the predicted age (two-stage read) does not remove the retrieval cost (-0.062 [-0.071, -0.053] at 16 pairs; pre-registered condition not met) but keeps the age (0.898). Secondary observation: with a key written twice it returns the later value in 0.956 of episodes at 2 pairs and 0.666 at 8, where every record without this read stays at 0.50. CNRM-8: a static record with learned fading reaches 0.627 at 8 pairs, so the difference there is +0.039 [+0.013, +0.065] (pre-registered margin +0.03 not met) and fading costs far less in plain retrieval; at 2 pairs the derotated read stays far ahead (0.956 against 0.652). CNRM-9, control tuned on that cell: confirmed at 2 pairs (+0.202 [+0.134, +0.270]) and gone by 4 pairs; at 8 pairs fading is better, most when the two writes are far apart (0.934 against 0.593). The CNRM branch is closed: a replication of known associative memories with its own controls, no advantage shown. |
| Does a record kept as a wave hold more under noise than a plain vector? (W0, side project [`wavy/`](wavy), simulation, no training) | No. Reliable capacity in bits per dimension, phase record against a plain slot vector of the same 512 numbers: 0.188 against 1.000 at 20 dB, 0.125 against 0.375 at 5 dB, equal at -5 and -10 dB. The phase record is limited by the crosstalk of its own pairs (16 pairs at most). A real-valued sign record gives the same capacity as the phase record: the complex form adds nothing. Direction closed by its stopping rule. |
| Is a failure at untrained lengths a failure of the output layer? (R0, one-night test after the close, [`readout/`](readout); GRU, LSTM, Transformer on three tasks, 15 seeds) | Inconclusive by the pre-registered rule: one task was learned by no model, one was solved at every length, and on temporal XOR the models failed too little to measure. Where they failed, a new linear readout on the frozen model was above the model's own output in all three (+0.039, +0.077, +0.098 at 8x the trained length). |

## Conclusion

The project is closed. Findings, each within the tested tasks, sizes and protocols:

1. **Computation through coupled resonant oscillators: no support.** Coupling and resonance never
   added a measurable gain; the model without coupling matched the full model on every task.
2. **The oscillator bank is a good writer into a memory, not a store.** It beats a GRU cell on
   associative recall only together with the memory (+0.104 with it, -0.355 without). The gain
   is a normalisation property of the drive and a write that keeps the key-value conjunction;
   a supervised GRU writer recovers 87% of it.
3. **Not a competitor to attention.** Better than a plain GRU on associative recall, far behind a
   causal Transformer at the trained condition (0.687 against 0.984), and slower.
4. **The resonant record works and is known.** As the memory of a sequence model it lifts
   associative recall from 0.575 to 0.999. Most of the gain comes from any multiplicative
   key-addressed record; the phase form is the mechanism of the Associative LSTM (2016).
5. **Time in the record: a narrow effect.** A rotating record gives the age of a record and the
   later of two values with two or three records, at a retrieval cost; fading is better elsewhere.
6. **Wave record under noise: no advantage** over a plain vector at any noise level.
7. **Failures at length were failures of the output layer.** Where a model was near chance on long
   sequences, a linear readout still read the answer from its state (0.93-1.00). Known in the
   literature; a last test of its size across model types was inconclusive.

What stands: controlled negative results on oscillatory computation, an account of why an
oscillator transport writes better into a gated memory, and an independent replication of
phasor associative memory with its own controls. Not tested: real radio or audio data, language
modelling, scaling.

## Layout

```
src/chordnet/     model, oscillator bank, resonance, coupling, pair features, memory, decoder, baselines, data
experiments/      delayed_recall.py, assoc_recall.py, state_ablation.py, linear_probe.py, compare_phase3x.py
configs/          small.yaml (delayed recall), assoc.yaml (associative recall)
tests/            pytest suite
docs/SUMMARY.md   the whole experiment in order, in plain language (start here)
docs/CHORDNET.md  specification, phase gates, all results, open issues (Part B)
wavy/             side project W0: wave record under noise (own README and governing text)
readout/          one-night test after the close: readout at untrained lengths (R0, inconclusive)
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
