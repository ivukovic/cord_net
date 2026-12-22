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
