# ChordNet B23 — Causal test of memory read usage
Version: 1.0 | Inference-only | Training budget: 0

## Motivation
B21 increased WK0B's linear recall probe from memory `m` by +0.099 versus WK0, but model accuracy did not improve clearly. B22 found WK0B ahead of G2B by about +0.05 on P16/G10 and P8/G50, while the additional WK0B-vs-WK0 accuracy benefit remained uncertain.

B23 tests whether the trained reader actually uses instance-specific memory contents, and whether SEP supervision increases that use.

## Checkpoints and data
- Existing WK0, WK0B and G2B checkpoints, 15 seeds each.
- G2 may be evaluated descriptively if already available.
- Use the exact B22 P16/G10 evaluation sequences and deterministic evaluation pipeline.
- No training, fine-tuning, calibration or checkpoint changes.

## Inference conditions
For each model, seed and sequence:

1. **INTACT:** normal inference.
2. **M-SHUFFLE:** at the query token only, replace the example's pre-read memory state `m_t` with memory from another example in the same seed and evaluation cell, using a fixed derangement of the batch. Keep current query representation/state `c_t` unchanged. Recompute the normal READ gate and decoder using the swapped `m_t`. Do not modify memory at earlier tokens.
3. **M-ZERO (secondary):** at the query token only, replace `m_t` with zeros; keep all other states unchanged.

Use the same fixed permutation for all model arms and paired seeds where batch layouts match. The permutation must have no fixed points. Do not shuffle labels, query tokens or any other state.

M-SHUFFLE preserves the batch-level marginal distribution of memory vectors while breaking correspondence between a query and its own stored history. M-ZERO is a stronger but potentially out-of-distribution intervention and is secondary only.

## Primary endpoint and contrast
Primary metric: model exact-match accuracy on P16/G10.

For each model define memory-use drop:

`D_model = accuracy(INTACT) − accuracy(M-SHUFFLE)`

Primary contrast:

`Δ = D_WK0B − D_WK0`

This tests whether SEP supervision increases functional dependence on the model's own memory beyond the unsupervised oscillator writer.

Use paired per-seed differences over the same 15 seeds and the established confidence-interval procedure.

Decision:
- CI wholly above `+0.03`: evidence that WK0B uses its own stored memory more than WK0 by a practically meaningful amount.
- CI wholly inside `[-0.03,+0.03]`: no practically meaningful increase in memory use demonstrated.
- Any other interval: inconclusive.

## Secondary endpoints
1. `D_G2B` and contrasts `D_WK0B − D_G2B`.
2. Accuracy under M-ZERO and its drop from INTACT.
3. Same intervention on P8/G50 as a secondary robustness cell, if compute permits.
4. Per-seed paired effects and accuracy by query/key category.

## Interpretation
- If M-SHUFFLE substantially reduces accuracy, the model relies on instance-specific memory at query time.
- If WK0B has a larger memory-use drop than WK0, SEP supervision likely increases functional use of memory, even if intact accuracy gains are small.
- If WK0B's probe advantage is not accompanied by greater memory-use drop, extra linearly decodable content may not be used by the trained reader.
- If all models are insensitive to M-SHUFFLE, investigate whether the task can be solved from current state or other shortcuts before drawing conclusions about memory quality.
- A larger shuffle drop does not automatically mean better memory: interpret it alongside intact accuracy. A model can rely heavily on incorrect memory and still perform poorly.

## Resource rule
Inference only. No extra seeds, training, architecture changes or auxiliary-loss tuning in B23.
