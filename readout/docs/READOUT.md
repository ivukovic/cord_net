# Readout

Governing document of a one-night test run after the close of ChordNet. Pre-registered here before the run; the result is recorded here after.

## Question

When a sequence model fails on sequences longer than the ones it was trained on, is the answer still in its final state, so that a new linear readout on the frozen model recovers it?

Background: on temporal XOR in ChordNet (`docs/CHORDNET.md`), where the model was near chance at long padding, one linear readout fitted on all lengths read the answer at 0.94 to 1.00, in two models. That was one task.

Literature check (2026-12-22, limited search, abstracts only): the pattern "represented, not read out" is known for large language models (counting, arithmetic); retraining the last layer is a standard fix for distribution shift (Kirichenko et al., 2022); for recurrent models the failure at length is explained by states not seen in training and repaired by short post-training of the whole model (Buitrago Ruiz and Gu, 2025). Not found: a measurement of how much of the length gap a new readout alone closes, side by side for recurrent models and a Transformer. This test can only add that measurement; the phenomenon itself is not new.

## R0 (pre-registered 2026-12-22)

**Models.** Hidden size 128: `gru` (one layer), `lstm` (one layer), `transformer` (two layers, four heads, pre-norm, sinusoidal positions, no attention mask). Each ends in one linear head on the state at the last position. For `lstm` the state is `h`.

**Tasks.** The answer is asked at the last token (a query token).

| Name | Sequence | Answer |
|---|---|---|
| `xor` | distractors, with two bit tokens at random positions | XOR of the two bits (2 classes) |
| `recall` | first token is one of 16 keys, then distractors | the key (16 classes) |
| `modsum` | digits 0 to 4 | their sum modulo 5 (5 classes) |

**Training.** Sequence length uniform in 8 to 32, one length per batch. 4000 steps, batch 128, Adam, gradient clipping 1.0. Learning rate per model and task from {0.0003, 0.001, 0.003} on seeds 100 and 101 by accuracy at length 32 (ties within 0.005 by lower final loss). Main run: seeds 0 to 14.

**Evaluation.** Lengths 32 (trained), 64, 128, 256. Per length 2000 test sequences and 4000 separate sequences to fit readouts. On the frozen model, from the state at the last position:

- `model`: the model's own head.
- `probe`: a linear readout fitted and tested at the same length.
- `pooled`: one linear readout fitted on all four lengths together.
- `transfer`: one linear readout fitted on 32, 64 and 128, tested on 256.
- `control`: the `pooled` readout on an untrained model of the same architecture.

Readouts are multinomial logistic regressions on standardised states (L-BFGS, weight decay 0.0001).

**Rules.**
- A seed counts if the model reaches 0.95 at length 32. A model-task cell is analysed if 10 or more of 15 seeds count; otherwise it is reported as "did not learn".
- A cell is *informative* if the mean accuracy of `model` falls by 0.10 or more from length 32 to 256.
- In an informative cell the readout *explains the failure* if, at length 256, `pooled` minus `model` is 0.10 or more with a paired 95% interval above 0, and `pooled` is 0.10 or more above `control`.

**Primary reading.** A task says *yes* if it has an informative cell and the readout explains the failure in more than half of its informative cells. The finding is *supported* if two or three tasks say yes; *not supported* if two or three tasks have informative cells and fewer than two say yes; otherwise *inconclusive*.

**Secondary.** `transfer` minus `model` at 256 (does the fix reach an unseen length); `probe` against `pooled`; lengths 64 and 128; share of the gap closed, (`pooled` − `model` at 256) / (`model` at 32 − `model` at 256).

**Stopping rule.** One run. Whatever the reading, no further experiment follows without a new decision of the owner.

**Limits known in advance.** Small models, synthetic tasks, one hidden size, a linear readout only, final state only. Cells where the model does not fail at length say nothing.

### R0 result (2026-12-23)

Run on the GPU from 02:00, all 135 trainings finished; `results/r0/`. No deviation from the protocol.

**Primary reading: inconclusive.** Only one of nine cells is informative, so the rule cannot be applied.

- `modsum`: no model learned it (0 of 15 seeds reach 0.95 at length 32 in each of the three models). The task says nothing.
- `recall`: every model answers 1.000 at every length up to 256. No failure, nothing to explain.
- `xor`: the models fail only mildly at length 256.

| `xor`, length 256 | model | pooled readout | pooled − model | drop from 32 |
|---|---|---|---|---|
| gru | 0.960 | 0.999 | +0.039 [+0.006, +0.072] | 0.040 |
| lstm | 0.883 | 0.960 | +0.077 [+0.027, +0.127] | 0.117 |
| transformer | 0.902 | 1.000 | +0.098 [+0.015, +0.180] | 0.098 |

The one informative cell (`lstm`, drop 0.117) does not meet the rule: the gain +0.077 is below the margin 0.10, although its interval is above 0 and the readout closes 0.66 of the gap. The Transformer misses the informative threshold by 0.002.

**What the numbers show outside the rule.** In all three models on `xor` the new readout is above the model's own head at length 256, with every interval above 0, and it returns accuracy to 0.96 to 1.00. The untrained control stays at chance (0.50), so the readout is not learning the task by itself. The direction agrees with the earlier finding; the size could not be measured, because these models generalise too well for the rule to apply. `transfer` (readout fitted on 32 to 128, tested on 256) gains less: +0.018, +0.051, +0.077, with the interval above 0 only for `lstm`.

Side observation: on `recall` the untrained Transformer control reads the key at 0.999 at length 32 and 0.619 at 256. A random Transformer already passes the first token to the last position, so the control is weak for that cell; it did not matter, since the cell is not informative.

**Decision.** By the stopping rule the test ends here. The question stays open: the design did not produce failures large enough to measure. A design that would (training on shorter lengths, or testing at 16 to 32 times the trained length) is a new experiment and needs a new decision of the owner.
