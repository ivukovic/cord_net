# ChordNet — B13–B21 synthesis and next phase
Version 1.0 | 2026-12-21

## Executive conclusion
B13–B21 show a reproducible advantage for oscillator WRITE in the tested associative-recall task. SEP pair-identity supervision improves both GRU WRITE and oscillator WRITE, but supervised WK0B remains ahead of supervised G2B. This supports a better task-relevant write representation under the tested setup. It does not yet prove general sequence-model superiority, better out-of-distribution generalization, or higher speed.

## Result chain

| Experiment | Main result | Interpretation |
|---|---|---|
| B13 | G2B recall(m) 0.473 vs G2 0.246; +0.227, CI [+0.194,+0.259] | SEP pair-identity supervision strongly improves GRU WRITE. |
| B14 | G2V bind@SEP 1.000 but recall(m) 0.374; G2B recall 0.473 | Perfect linear pair decoding at the value position is insufficient; SEP supervision performs better. |
| B15 | Gate transplantation caused severe distribution mismatch | Not causally interpretable. |
| B16 | Replacing G2B W with G2 W reduces recall(m) by 0.099; reciprocal transplant barely helps G2 | G2B's W contributes together with its upstream representation; transplant is confounded by feature-distribution shift. |
| B17 | WK0/W `||c_write||` similar to G2; G2B alone has large norm; gate saturation broadly similar | Simple norm/saturation explanation for oscillator advantage is unsupported. |
| B18 | Gap WRITE suppression gives only +0.013 differential recall; SEP erase suppression ~0 | Gap writes / SEP erases do not explain the main recall gap. |
| B19 | Bind on candidate: WK0 0.791 vs G2 0.419; on Δm: 0.685 vs 0.234; similar Δm norms, higher WK0 rank | Difference is already present in candidate content; G2 loses more information through gating. |
| B20 | Decorrelation raises bind(Δm) by 0.094 and rank by 0.76, but recall changes +0.003 (CI [−0.011,+0.017]) | Unsupervised decorrelation alone does not reproduce useful oscillator write content. |
| B21 | WK0B−WK0 recall(m) +0.099, CI [+0.072,+0.126]; WK0B−G2B +0.135, CI [+0.097,+0.172] | SEP supervision adds value to oscillator WRITE, which remains ahead of supervised GRU WRITE. |

## Key B21 numbers

| Metric | WK0 | WK0B | Difference |
|---|---:|---:|---:|
| P8/G10 task accuracy | 0.689 | 0.713 | +0.024, CI [−0.010,+0.058] |
| Held-out P2 | 0.518 | 0.443 | −0.075, CI [−0.222,+0.071] |
| Recall probe from m | 0.508 | 0.607 | +0.099, CI [+0.072,+0.126] |
| Bind probe on Δm | 0.685 | 0.854 | +0.169 |
| Effective rank of Δm | 24.4 | 27.3 | +2.9 |

WK0B vs G2B:
- recall(m): +0.135, CI [+0.097,+0.172];
- task accuracy: +0.064, CI [+0.027,+0.101];
- bind on candidate and c_write: same reported values (0.966 / 1.000);
- bind on Δm: WK0B higher by 0.081;
- effective rank of Δm: WK0B higher by 4.2.

The recall-probe gain is clear, but WK0B does not yet show a statistically clear P8/G10 accuracy gain over WK0 or a held-out P2 gain. Probe accuracy is not the same as the model actually using memory.

## Overall conclusions
1. PairFeatures alone do not explain the oscillator advantage; G2 already has the same PairFeatures and projection shape.
2. Simple signal norm, gate saturation, and write timing do not explain it (B17–B18).
3. Generic feature decorrelation does not reproduce it (B20).
4. The strongest localization is the content/geometry of the write representation: B19 finds a large difference already at candidate, and WK0 has higher effective rank in Δm at similar norm.
5. SEP identity supervision helps both families, but does not erase the WK0 advantage (B13, B21).
6. Functional generalization remains unproven; B21's probe gain does not translate into a clear held-out P2 or task-accuracy gain.
7. No speed conclusion follows. Runtime and throughput must be measured independently.

## Recommended next phase: B22 — functional generalization

Do not spend the next cycle on another gain, rank penalty, gate transplant, or auxiliary-loss dose. The immediate uncertainty is whether WK0B's stronger write representation improves actual retrieval outside the exact training condition.

### Arms
- WK0: oscillator WRITE baseline.
- WK0B: oscillator WRITE with SEP pair-identity auxiliary loss, weight 0.1.
- G2B: GRU WRITE with the same SEP pair-identity auxiliary loss, weight 0.1.

Use matched 15 seeds, same model budgets and training protocol where applicable. No architecture changes.

### Evaluation
Keep P8/G10 as the in-distribution reference. Preregister a held-out matrix changing one factor at a time:
- pair count beyond training (e.g. P16);
- longer gap than G10;
- unseen key–value combinations / held-out pair identities.

Report each condition separately. Do not combine distribution shifts into one opaque score.

### Primary endpoint
Model exact-match accuracy on one held-out condition selected before training. Recommended: P16 at the original gap, if the task generator supports this without changing other semantics.

Primary contrast: `WK0B − G2B` on held-out exact-match accuracy, paired by seed.

Decision:
- CI wholly above +0.03: evidence of better oscillator-WRITE generalization on that condition.
- CI wholly inside [−0.03,+0.03]: practical equivalence.
- Otherwise: inconclusive.

Secondary: WK0B−WK0; recall probe from m; bind probe on Δm; original P8/G10 accuracy; held-out P2; tokens/s, wall-clock and peak memory.

## Owner decision / resource gate
B22 is a proposal only. Do not launch until explicitly approved. Before launch, verify the held-out condition is absent from training and freeze data-generation seeds/configuration.

If B22 shows a robust functional advantage, proceed to a second task family and profile efficiency. If it does not, return to mechanism work; do not claim general ChordNet superiority from recall probes alone.
