# ChordNet — B13–B21 synthesis and next phase
Version: 1.0  
Date: 2026-12-21  
Status: Research synthesis and proposal; no new training authorized.

## Executive conclusion

Across B13–B21, the oscillator WRITE branch (WK0) shows a reproducible advantage in the quality of information written into memory on the tested associative-recall task. SEP pair-identity supervision improves both GRU WRITE (G2B) and oscillator WRITE (WK0B), but the supervised oscillator remains ahead of the supervised GRU.

This is evidence for a better task-relevant write representation under the tested setup. It is not yet evidence that ChordNet is a generally better sequence model, that it generalizes better, or that it is faster.

## B13–B21 result chain

| Experiment | Main result | Defensible interpretation |
|---|---|---|
| B13 | G2B recall(m) 0.473 vs G2 0.246; +0.227, CI [+0.194,+0.259] | SEP pair-identity supervision strongly improves GRU WRITE. |
| B14 | G2V has bind@SEP 1.000 but recall(m) 0.374; G2B recall 0.473 | Perfect linear pair decoding at a value-token position is insufficient; SEP supervision performs better. |
| B15 | Gate transplantation caused severe distribution mismatch; same-seed/cross-seed control exposed incompatibility | Gate transplant result is not causally interpretable. |
| B16 | Replacing G2B W with G2 W reduces recall(m) by 0.099; reciprocal transplant barely helps G2 | G2B's learned W contributes in interaction with its upstream representation; transplant is confounded by feature-distribution shift. |
| B17 | WK0/W `||c_write||` similar to G2; G2B alone has very large norm; gate saturation broadly similar | A simple signal-norm/saturation explanation for oscillator advantage is not supported. |
| B18 | Gap WRITE suppression gives only +0.013 differential recall; SEP erase suppression ~0 | Timing of gap writes / SEP erases does not explain the main recall gap. |
| B19 | Bind on candidate: WK0 0.791 vs G2 0.419; on Δm: 0.685 vs 0.234; equal-ish Δm norms, higher WK0 effective rank | A large representational difference is already present in candidate content; G2 loses additional information through gating. |
| B20 | Candidate decorrelation raises bind(Δm) by 0.094 and rank by 0.76, but recall changes only +0.003 (CI [−0.011,+0.017]) | Unsupervised decorrelation alone does not reproduce useful oscillator write content. |
| B21 | WK0B vs WK0: recall(m) +0.099, CI [+0.072,+0.126]; WK0B vs G2B: +0.135, CI [+0.097,+0.172] | SEP supervision adds value to oscillator WRITE, and supervised oscillator WRITE remains ahead of supervised GRU WRITE. |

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

Interpretation: WK0B's recall advantage is statistically clear, but the improvement does not yet translate into a statistically clear P8/G10 accuracy gain or held-out P2 gain. Do not equate probe accuracy with the model's actual use of memory.

## Overall conclusions

1. **The oscillator WRITE advantage is not explained by PairFeatures alone.** G2 already has the same PairFeatures and projection shape.
2. **It is not explained by simple amplitude/norm, gate saturation, or write timing.** B17–B18 do not support these explanations.
3. **It is not explained by generic feature decorrelation.** B20 increases rank and bindability without improving recall.
4. **The strongest localization is the content and geometry of the write representation.** B19 shows the difference already at candidate; WK0's memory increment has higher effective rank at similar norm.
5. **SEP pair-identity supervision is powerful but does not erase the architecture gap.** B13 and B21 show improvements in both families, with WK0B ahead of G2B.
6. **Functional generalization remains unproven.** B21's recall-probe gain is not accompanied by a clear held-out P2 or task-accuracy gain.
7. **No speed conclusion follows.** Runtime and throughput must be measured independently before claiming a practical advantage.

## Recommended next phase: B22 — functional generalization, not another mechanism tweak

Do not spend the next cycle on another gain, rank penalty, gate transplant, or auxiliary-loss dose. The immediate uncertainty is whether WK0B's stronger write representation improves actual retrieval behavior outside the exact training condition.

### Proposed arms
- **WK0:** existing oscillator WRITE baseline.
- **WK0B:** oscillator WRITE with SEP pair-identity auxiliary loss, weight 0.1.
- **G2B:** GRU WRITE with the same SEP pair-identity auxiliary loss, weight 0.1.

Use matched 15 seeds, same model budgets and training protocol where applicable. No further architecture changes.

### Task/evaluation change
Keep the same associative-recall task family, but preregister a held-out evaluation matrix that changes one factor at a time:
- pair count beyond the trained P8 condition (e.g. P16);
- longer gap than the trained G10 condition;
- unseen key–value combinations / held-out pair identities.

Keep the original P8/G10 evaluation as an in-distribution reference. Do not mix all shifts into one opaque score; report each cell separately.

### Primary endpoint
Model exact-match accuracy on the preregistered held-out associative-recall conditions, with one primary condition chosen before training (recommended: P16 at the original gap, if the task generator supports it without changing other semantics).

Primary contrast:
`WK0B − G2B` on held-out exact-match accuracy, paired by seed.

Decision:
- CI wholly above +0.03: evidence that oscillator WRITE generalizes better than supervised GRU WRITE on that condition.
- CI wholly inside [−0.03,+0.03]: practical equivalence on that condition.
- Otherwise: inconclusive.

Secondary:
- WK0B − WK0;
- recall probe from m;
- bind probe on Δm;
- original P8/G10 task accuracy;
- held-out P2;
- tokens/s, wall-clock and peak memory.

### Why this next
B13–B21 already provide substantial mechanism localization. Another small manipulation of the same training setup risks optimizing the probe rather than demonstrating a useful capability. B22 asks whether the discovered write advantage matters for a more demanding retrieval task and whether it survives distribution shift.

## Owner decision / resource gate

B22 is a proposal only. Do not launch until explicitly approved. Before launch, verify that the chosen held-out condition is not already present in training and freeze the data-generation seed/configuration. Keep the primary endpoint and equivalence margin preregistered.

If B22 shows a robust functional advantage, proceed to a second task family and then profile efficiency. If it does not, return to mechanism work; do not claim a general ChordNet advantage from recall probes alone.
