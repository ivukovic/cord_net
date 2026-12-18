# Changelog

Non-normative. The contract is `docs/CHORDNET.md`.
Entries reference spec sections instead of restating equations.

## Experiment B implemented (2026-12-14)

- §12.1 concrete task; `AssociativeRecallConfig`, `AssociativeRecallTask`, `configs/assoc.yaml`,
  `experiments/assoc_recall.py`, `tests/test_assoc.py`. Cross-delay probes (`--transfer-from`).
- §14 Phase 3.x: next experiments recorded.

## B13 code rename (2026-12-14)

- `chordnet.chord` -> `chordnet.pair_features`, `Chord` -> `PairFeatures`, `ChordConfig` ->
  `PairFeaturesConfig`, config key `chord` -> `pair_features`; decoder/memory argument
  `chord_dim` -> `rep_dim`. Old state-dict keys (`chord.`) and configs load (test added).

## Phase 3.x baselines and result (2026-12-14)

- `src/chordnet/baselines.py` (oscillator SSM, GRU, causal Transformer; shared embedding,
  memory, decoder; parameter matching within 10%), `tests/test_baselines.py`.
- `experiments/delayed_recall.py`: `--model`, `--set SECTION.KEY=VALUE`.
- `experiments/linear_probe.py`, `experiments/compare_phase3x.py`.
- §14 Phase 3.x result: outcome A (GRU/Transformer beat ChordNet; kappa=0 no change);
  Phase 2 closed; B12 updated.

## Phase 2d result (2026-12-13)

- §14 Phase 2d results: key held in m; oscillator state not used when m exists; B3 resolved
  for this task. New `experiments/state_ablation.py`, `--save-checkpoints`, per-row read gate trace.

## Naming: Chord vs pair-feature map (2026-12-13)

- B13 decided: "Chord" reserved for the research concept; §5 renamed pair-feature map.
  Code rename (`chord` -> `pair_features`, `PairFeatures`) deferred until Phase 2d ends.

## Pulse/Chord/CNRM research brief (2026-12-13)

- §1.1 points to the collaborator brief; §14 Phase 3.y extended to Pulse -> Chord -> CNRM
  with gating order and per-mechanism requirements; B13 (term "Chord"), B14 (quadratic
  pair features); Part D decision. Brief moved to `docs/archive/`.

## CNRM research branch (2026-12-13)

- §14 Phase 3.y added (proposed, non-normative); Part D decision recorded.
- Concept moved to `docs/archive/ChordNet_CNRM_ChordNet_Resonant_Memory_v0.1.md`.

## Phase 2c result (2026-12-13)

- §14 Phase 2: Phase 2c factorial and scaling results, memory-contribution criterion,
  open Phase 2d controls; B3 partly resolved.

## Phase 2b result and Phase 2c replication (2026-12-13)

Proposed commit: `feat(phase2): coupling-aware stability and memory gate diagnostics; replication`

- §14 Phase 2: Phase 2b single-seed result recorded; Phase 2c replication plan.
- `ChordNet.forward_chunk(..., trace)` and `SelectiveMemory.forward(..., trace)`:
  optional diagnostics (K_t per token, gate means, saturation). No change to the math.
- `experiments/delayed_recall.py`: stability over the real K_t (fixes K = None in the
  final check), gate/saturation logging, `--tag`.
- Test: tracing leaves outputs unchanged and records per-token values.
- Benchmark (N=32, seq 32): CPU fp32 6586 / 17464 tok/s at batch 64 / 256;
  CUDA bf16 2676 / 11057 tok/s (`outputs/benchmark_device_20261213-095746`).

## SSM/LRU baseline decision (2026-12-12)

Proposed commit: `docs(chordnet): add oscillator SSM/LRU baseline and remove duplicate`

- B12 added to the conflict register; B2 partly decided.
- §14 Phase 3.x: mandatory oscillator SSM/LRU control group, comparison set,
  ablations, metrics, pass criterion. §12.3 and §13 list the SSM/LRU baseline.
- C10: precision of claims (matrix operations, memory and compute complexity,
  temporal structure, interpretability, novelty).
- Part D: two owner decisions recorded.
- Removed `docs/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md` after a
  SHA-256 match with the archived copy (D87ABF3C...6EC102); the archive and Part C are kept.
- The proposal itself moved to `docs/archive/`.

## Phase 2 extension (2026-12-12)

- §14 Phase 2 task changed to marked delayed recall with interference; train delays
  10-100 (one chunk, full gradient), evaluation at 20/100/200/500/1000 without gradients.
- `DelayedRecallConfig`: `delay` replaced by `num_interfering`, `train_delay`,
  `eval_delays`; `MARK` token added, so `model.vocab_size` 33 -> 34.
- New `tests/test_data.py`. The first Phase 2 run (unmarked task) is kept in outputs/ as history.

## v0.3.1 unified (2026-12-12)

- Philosophy v1.0 (Part P), Challenge v1.0 (Part C) and the v0.3.1 contract (Part S)
  merged into `docs/CHORDNET.md`. Part S numbering (§1-§20) unchanged; no equation changed.
- New: precedence rules, conflict register (Part B, B1-B11), owner decisions (Part D).
- Part S §1.1 now points to Parts P and C instead of duplicating them.
- All source documents moved to `docs/archive/`.

## v0.3.1: contract for the next commit (2026-12-12)

The project is not a git repository yet. Proposed commit message:

```
feat: ChordNet v0.3.1 specification and implementation contract

Spec becomes the single source of truth; code, config and tests aligned.

- §4.1 sigmoid frequency cap omega_max = alpha*2/dt (D1)
- §4.3 resonance interface: resonance.kind (harmonic_baseline implemented;
  continuous_kernel, learned declared and fail loudly), contract tests
- §4.4 single rate-limited EMA equation, one state (D5); gate context
  g_t = [e_t; x_hat_{t-1}] (D2)
- §4.7 coupled stability: worst-case lambda_max(Omega^2 + kappa L) bound at
  construction (beta), exact spectrum and damped Euler-Cromer spectral radius
  at runtime, coupling change bound
- §4.9 frequency modulation uses g_t, never the current chord
- §6.3 decoder reads m_t before write (D3)
- §7/§15 explicit lifecycle for x, v, m, x_ema, v_ema, gate_ema, gate_ready;
  first_gate with per-row ready flag (D6)
- Appendix A: known limitations (damping vs cap, resonance max < 1)

Co-Authored-By: Claude Code <noreply@anthropic.com>
```

### Changes by layer

| Spec | Config | Code | Tests |
|---|---|---|---|
| §4.1 cap | `omega_max_factor` | `oscillator.omega_from_raw` | `test_frequency_cap_*` |
| §4.3 kinds | `resonance.kind`, `temperature`, `sigma`, `sigma_min` (renamed from `softmin_temperature`, `sigma_init`) | `resonance.build_resonance`, `HarmonicResonance` | `test_resonance_contract.py`, `test_resonance.py` |
| §4.4 EMA | `ema_rho`, `max_gate_delta` | `coupling.DynamicCoupling.forward` | `test_single_equation_ema_with_bounded_step`, `test_first_gate_initialization_per_row`, `test_gate_rate_limit_bounds_coupling_change` |
| §4.7 stability | `coupled_stability_factor` (new), `stability_limit` removed | `OscillatorBank.stability_diagnostics`, `check_runtime_stability`, `worst_case_coupled_omega_dt` | `test_exact_coupled_spectrum_*`, `test_worst_case_bound_*`, `test_spectral_radius_matches_scalar_euler_cromer_theory`, `test_cap_alone_is_not_sufficient_with_damping` |
| §7 state | – | `State.gate` renamed `gate_ema` | `test_state.py` |

### Equivalence with the Phase 2 run already in progress

Run `outputs/phase2_delayed_recall_20261212-203750` was started before this change,
with the code that already implemented D1, D2, D3, D5 and D6. Its numerical model is
identical to the v0.3.1 contract:

- `softmin_temperature: 0.05` = `temperature: 0.05`; `sigma_init: 0.2` = `sigma: 0.2`;
  `sigma_min` unchanged; the harmonic equations are unchanged (kind = harmonic_baseline).
- `coupled_stability_factor` adds a check only; it does not change the dynamics. For
  the small config the worst case is 1.6005 < 1.9, so the run would also pass the new
  construction check.
- `State.gate` became `gate_ema` by name only.

### Superseded documents

- `docs/DECISIONS.md` (removed): its content is now in the spec (§4.1, §4.4, §4.6,
  §4.7, §6.3, §7, §15, Appendix A).
- `docs/archive/ChordNet_v0.3.1_Sound_Vibration_Research_Specification.original.md`:
  the v0.3.1 draft before the contract changes.

- 2026-12-14: Pair-feature ablations (none / amplitude) on marked recall recorded in CHORDNET.md Phase 3.x.
- 2026-12-14: Experiment B (associative recall) results for ChordNet, kappa=0, GRU, OSSM, Transformer recorded in CHORDNET.md.
- 2026-12-14: Phase 3.z defined (CHORDNET.md): model kind chordnet_rnn (ChordNet with GRU transport, h=[x;v]); ChordNet(cfg, transport=...) in model.py; --model chordnet_rnn in assoc_recall.py and delayed_recall.py; test_gru_transport_isolation_control. 108 tests pass.
- 2026-12-14: Phase 3.z result recorded (chordnet_rnn vs ChordNet on Experiment B).
- 2026-12-14: Phase 3.z replication pre-registered (15 seeds, primary endpoint P8/G10 paired difference).
- 2026-12-14: Phase 3.z replication (15 seeds) recorded: primary endpoint passes (+0.031 [+0.015,+0.047]).
- 2026-12-14: oscillator.learn_omega (default true) added for the Phase 3.z fixed-frequency ablation; test in test_oscillator.py; 109 tests pass. Ablation launched (seeds 0-14).
- 2026-12-14: Fixed-frequency ablation (15 seeds) recorded: in-dist gain needs learned omega; held-out gain does not.
- 2026-12-14: excitation_scaling "constant" (RMS-matched, per-mode scaling removed) + amplitude logging in assoc_recall; excitation ablation pre-registered.
- 2026-12-14: Excitation-scaling ablation (15 seeds x 2 arms) recorded: per-mode omega^2 scaling carries both Phase 3.z effects.
- 2026-12-14: excitation_scaling "calibrated" (equal simulated per-mode response), per-mode amplitude logging, --precision flag in assoc_recall; equal-response control pre-registered. 111 tests pass.
- 2026-12-15: Equal-response control (15 seeds) recorded: calibrated matches omega^2, beats constant 15/15; isolation phase closed.
- 2026-12-15: excitation_scaling "calibrated_learned" (learnable per-mode scale initialised at calibrated); init-only vs persistent calibration pre-registered. 112 tests pass.
- 2026-12-15: Init-only vs persistent calibration (15 seeds) recorded: learned scales from calibrated init beat fixed calibrated 15/15; scales shrink ~5x.
- 2026-12-15: excitation_scaling "calibrated_global" (one learned global gain) + oscillator.scale_decay flag (weight decay 0 on learned scales); global-vs-per-mode control pre-registered. 113 tests pass.
- 2026-12-16: Global gain vs per-mode scales (15 seeds) recorded: one learned global gain matches or beats per-mode scales; gain 0.15 in all seeds; scale weight decay has no detectable effect.
- 2026-12-16: oscillator.excitation_gain (fixed multiplier on calibrated scales); fixed-gain 0.15 control pre-registered. 114 tests pass.
- 2026-12-16: Fixed gain 0.15 vs learned gain recorded (learned better held-out P2, equal in-dist); learned global gain vs chordnet_rnn: +0.104 P8, +0.179 held-out P2.
- 2026-12-16: Experiment B2 temporal XOR (§12.4): task, `configs/xor.yaml`, `experiments/xor_recall.py`, tests; pilot and pre-registration (A vs E vs `chordnet_rnn`, seeds 0-4, primary A - R at g = 32).
- 2026-12-16: Experiment B2 result: A - chordnet_rnn at g = 32 +0.241 [+0.155, +0.326] 5/5, g = 64 +0.381; fixed gain 0.15 weaker at g = 64; learned gain 0.33-0.60 on XOR.
- 2026-12-16: Experiment B2 replication pre-registered (A vs chordnet_rnn, seeds 5-14 added, primary g = 32 over 15 seeds).
- 2026-12-16: Experiment B2 replication: A - chordnet_rnn at g = 32 +0.250 [+0.158, +0.342] 14/15 (seeds 5-14 alone +0.254 9/10); g = 64 +0.208.
- 2026-12-16: Experiment B2 unequal-gap evaluation (eval_gap_triples), per-seed weight checkpoints in xor_recall; pre-registered A vs chordnet_rnn, 15 seeds.
- 2026-12-16: Experiment B2 unequal gaps: A - chordnet_rnn +0.307 [+0.236, +0.377] 15/15 on the three-triple mean; retrained equal-gap cells reproduce exactly.
- 2026-12-16: Hold time vs total length on saved XOR weights (experiments/xor_eval_ckpt.py): hold time is not limiting (A 0.92-0.96 at fixed length); padding before/after the bits is.
- 2026-12-16: XOR final-state linear probes (experiments/xor_probe.py) pre-registered and launched.
- 2026-12-16: XOR probes: bits and XOR stay linearly decodable (0.93-1.00) where the model is near chance; transfer probe tracks the model -> readout drift, not storage loss. In A the answer is in memory m.
- 2026-12-16: Pooled XOR probe pre-registered and launched.
- 2026-12-16: Pooled XOR probe: one linear readout solves all padding lengths in both arms (0.94-1.00); length failure is readout generalization, not storage.
- 2026-12-17: B3 (XOR, train gaps U[0,32], A vs R, 15 seeds, CPU+GPU queue): training failed, 14/15 seeds per arm at chance even at g=4; comparison not interpreted (pre-registered rule). Next: curriculum, owner decision.
- 2026-12-17: B3c pre-registered: XOR curriculum U[0,8] -> U[0,16] -> U[0,32], primary A-R at g=128; `task.train_gap_schedule`, phase checkpoints, `configs/xor_curriculum.yaml`.
- 2026-12-18: B3c result (XOR curriculum, 15 seeds): all seeds learn in both arms; primary A-R at g=128 = -0.178 [-0.334, -0.021], GRU cell better; the B2 oscillator advantage does not survive training on long padding. Pooled probe still reads the answer at every length in both arms.
- 2026-12-18: B3d result (XOR, memory disabled, 15 seeds): GRU cell learns 15/15, oscillators 3/15; A0-R0 at g=32 -0.411 [-0.529, -0.293]. Oscillator transport alone is the weaker carrier. `xor_probe.py` reads the memory mode from the checkpoint name.
