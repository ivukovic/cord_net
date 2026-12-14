# ChordNet v0.3

## Corrected Architecture & Implementation Specification

**Status:** Research and implementation specification\
**Version:** 0.3\
**Date:** 2026-12-12\
**Architecture:** ChordNet -- Harmonic Neural Architecture

------------------------------------------------------------------------

## 1. Purpose and research stance

### 1.1 Foundational principle: sound, vibration, and wave interactions

ChordNet is a **sound-inspired computational architecture** grounded in vibration, frequency, phase, resonance, interference, and nonlinear wave interactions. The guitar, strings, chords, and musical terminology are explanatory metaphors only. They are not physical or musical constraints on the architecture.

The research objective is not to imitate a musical instrument or reproduce conventional music theory. ChordNet must be free to explore vibrational relationships and emergent dynamic patterns that have no direct equivalent in human music, hearing, or acoustic instruments.

The architecture should investigate, where mathematically useful:
- harmonic and inharmonic frequency relationships;
- multiple and context-dependent resonance peaks;
- phase synchronization and phase drift;
- constructive and destructive interference;
- beat frequencies and amplitude modulation;
- nonlinear oscillator coupling;
- dynamic frequency interactions and emergent synchronization;
- self-organizing frequency structures.

Do not restrict resonance ratios to conventional musical intervals. The current finite harmonic-ratio set in the baseline resonance module is an initial experimental mechanism, not a definition of resonance and not a permanent architectural limit. Implement it as a configurable baseline and design the resonance interface so alternative continuous, learned, multi-peak, or data-driven compatibility functions can be evaluated.

The word *chord* refers to a joint vibrational state or interaction pattern among multiple oscillators. It does not imply a musical chord, a fixed number of notes, or a relationship recognizable by human listeners.

### 1.2 Research stance

ChordNet investigates whether information processing based on
interacting dynamic oscillators, harmonic relationships, chord
representations, and persistent selective memory can provide useful
alternatives or complements to conventional sequence models.

This document defines an implementable, testable architecture. It does
**not** claim that ChordNet is superior to GRU, LSTM, or Transformer
models. Such claims require controlled experiments.

The implementation must prioritize: 1. mathematical correctness; 2.
numerical stability; 3. bounded and usable memory; 4. computational and
memory scalability; 5. reproducible experiments; 6. fair baseline
comparisons.

Do not fabricate results, benchmark numbers, or claims. Every reported
result must come from an executed experiment with recorded
configuration, seed, hardware, and software versions.

## 2. Hardware and software environment

### 2.1 Target hardware

Primary development target: laptop with NVIDIA GeForce RTX 5070 Laptop
GPU. Do not hard-code VRAM capacity. Detect it at runtime.

At startup, record: - GPU name and compute capability; - total and
currently free VRAM; - CUDA and cuDNN versions; - PyTorch version; - CPU
model and system RAM; - selected precision mode.

The model must support CUDA and CPU fallback. CUDA OOM must be caught at
the training orchestration level, logged, and handled by reducing batch
size or sequence length where configured. Do not silently skip failed
experiments.

### 2.2 Numerical precision

-   Keep oscillator states `x`, `v`, and persistent memory `m` in FP32.
-   Keep sensitive accumulations, energy diagnostics, Laplacian
    construction, and stability calculations in FP32.
-   Use BF16 autocast for eligible linear layers and projections when
    supported.
-   FP16 may be offered as an optional fallback, with gradient scaling.
-   Never allow autocast to silently downcast persistent state updates.
-   Add tests asserting state dtypes.

### 2.3 Dependencies

Declare all runtime and development dependencies in `pyproject.toml` or
a pinned requirements file. At minimum include: - `torch` - `numpy` -
`PyYAML` - `pytest` - `tqdm` - `matplotlib`

Add optional profiling dependencies only when used, such as `psutil` or
a PyTorch profiling utility. Record exact versions in experiment
outputs.

## 3. Architecture overview

For each token, ChordNet performs:

1.  token embedding;
2.  input excitation generation;
3.  dynamic coupling gate calculation **once per token**;
4.  oscillator integration over a fixed number of substeps;
5.  chord feature construction and scalable projection;
6.  selective persistent-memory read, write, and erase;
7.  decoder projection to vocabulary logits.

The recurrent state carried between tokens consists of: - oscillator
displacement `x`; - oscillator velocity `v`; - persistent memory `m`.

The model must define explicit state initialization, carry, reset, and
detach behavior.

## 4. Mathematical model

### 4.1 Oscillator state

For `N` strings, define:

\[ x_t,v_t`\in`{=tex}`\mathbb{R}`{=tex}\^{N} \]

where `x` is displacement and `v` is velocity. Each oscillator has
positive natural frequency (`\omega`{=tex}\_i) and positive damping
coefficient (`\zeta`{=tex}\_i).

Parameterize them to ensure positivity:

\[
`\omega`{=tex}*i=`\omega`{=tex}*{`\min`{=tex}}+`\operatorname{softplus}`{=tex}(a_i)
\]

\[
`\zeta`{=tex}*i=`\zeta`{=tex}*{`\min`{=tex}}+`\operatorname{softplus}`{=tex}(d_i)
\]

Bounds and initialization must be configurable. The implementation must
log the distribution of learned frequencies and damping values during
training to detect collapse or pathological concentration.

### 4.2 Input excitation and coupling force

Let (e_t) be the token embedding and
(U(e_t)`\in`{=tex}`\mathbb{R}`{=tex}\^{N}) the learned input projection.

The total force is:

\[ F_t=`\tanh`{=tex}(U(e_t))-`\kappa `{=tex}L_t x_t \]

**Important:** the linear coupling term must remain outside `tanh`. Do
not implement `tanh(U(e) - κLx)`. Keeping the coupling linear preserves
the intended Laplacian structure and permits the stated fixed-coupling
energy analysis.

The bounded input excitation is component-wise. The coupling term is not
artificially bounded by the activation function.

### 4.3 Natural resonance compatibility

Resonance compatibility must be symmetric with respect to frequency
ratios above and below one.

For the initial baseline only, let the configurable harmonic ratio set be:

\[ H={1,2,3,4,5} \]

Use a symmetric ratio set for this baseline:

\[ H_s=H`\cup`{=tex}{1/q:q`\in `{=tex}H} \]

A smooth soft-min distance is preferred over a hard minimum:

\[ d\_{ij}=-`\tau`{=tex}*r`\log`{=tex}`\left`{=tex}(
`\sum`{=tex}*{q`\in `{=tex}H_s}
`\exp`{=tex}`\left[-\frac{|\log(\omega_i/\omega_j)-\log q|}{\tau_r}\right]`{=tex}`\right`{=tex})
\]

For numerical stability, implement this with `logsumexp`. Because the
expression is a soft minimum, account for its small
temperature-dependent offset when interpreting distances. An alternative
normalized softmin may be used if documented and tested.

Convert distance into a bounded resonance affinity:

\[ R\_{ij}=`\exp`{=tex}(-d\_{ij}/`\sigma`{=tex}\_r) \]

Use a nonnegative, symmetric construction and explicitly set
(R\_{ii}=0). Clamp or otherwise numerically protect the result if
needed. Unit tests must verify symmetry and finite values.

### 4.4 Dynamic low-rank coupling gate

Use rank-(r) embeddings (q_i`\in`{=tex}`\mathbb{R}`{=tex}\^{r}), with
(r`\ll `{=tex}N), rather than a single scalar per oscillator.

For context vector (c_t), produce per-string gate embeddings (q_i(c_t))
and optional biases (b\_{ij}). A fully learned dense (N`\times `{=tex}N)
bias matrix is not permitted for large configurations unless explicitly
selected as a small-model ablation.

A scalable default is:

\[ G\_{ij}\^{\*}(t)=`\sigma`{=tex}`\left`{=tex}(b_0+
q_i(c_t)\^`\top `{=tex}q_j(c_t)/`\sqrt{r}`{=tex}`\right`{=tex}) \]

Then apply coupling rate limiting:

\[
`\bar `{=tex}G_t=`\rho`{=tex}`\bar `{=tex}G\_{t-1}+(1-`\rho`{=tex})G_t\^{\*}
\]

where (0`\leq`{=tex}`\rho`{=tex}\<1). This EMA is the required baseline
rate limiter. An optional hard per-step bound may additionally be
applied:

\[ G_t=`\bar `{=tex}G\_{t-1}+
`\operatorname{clip}`{=tex}(`\bar `{=tex}G_t-`\bar `{=tex}G\_{t-1},-`\delta`{=tex}\_G,`\delta`{=tex}\_G)
\]

The final coupling matrix is:

\[ K_t=R`\odot `{=tex}G_t \]

Enforce: - (K_t=K_t\^`\top`{=tex}); - (K\_{ii}=0); -
(K\_{ij}`\geq0`{=tex}).

Construct the graph Laplacian:

\[ D\_{ii}=`\sum`{=tex}*jK*{ij},`\qquad `{=tex}L_t=D-K_t \]

For symmetric nonnegative (K_t), (L_t) is positive semidefinite. Unit
tests must check symmetry, zero diagonal of `K`, nonnegative entries,
and Laplacian PSD within numerical tolerance for small test matrices.

**Lifecycle rule:** compute `K_t` and `L_t` once per token, then reuse
them for all oscillator integration substeps for that token. Do not
recompute or retain a separate full dense `K` for every substep.

### 4.5 Oscillator dynamics

The continuous-time equation is:

\[ `\ddot{x}`{=tex}+2Z`\Omega`{=tex}`\dot{x}`{=tex}+`\Omega`{=tex}\^2x
=`\tanh`{=tex}(U(e_t))-`\kappa `{=tex}L_t x \]

where:

\[
`\Omega`{=tex}=`\operatorname{diag}`{=tex}(`\omega`{=tex}\_1,`\ldots`{=tex},`\omega`{=tex}\_N),`\quad`{=tex}
Z=`\operatorname{diag}`{=tex}(`\zeta`{=tex}\_1,`\ldots`{=tex},`\zeta`{=tex}\_N)
\]

Equivalently:

\[
a_t=`\tanh`{=tex}(U(e_t))-2Z`\Omega `{=tex}v_t-`\Omega`{=tex}\^2x_t-`\kappa `{=tex}L_t
x_t \]

The implementation must use this decomposition consistently. Do not
apply damping or stiffness twice.

### 4.6 Amplitude normalization

Without normalization, the approximate static displacement scales as
(F/`\omega`{=tex}\^2), which can cause low-frequency oscillators to
dominate.

Implement configurable excitation scaling:

\[ F\^{input}\_i=s_i`\tanh`{=tex}(U(e_t)\_i) \]

with default:

\[
s_i=`\operatorname{clip}`{=tex}(`\omega`{=tex}*i\^2,s*{`\min`{=tex}},s\_{`\max`{=tex}})
\]

This is an experimental design choice, not a physical necessity. Compare
at least: - no frequency scaling; - (`\omega`{=tex}\_i\^2) scaling; -
normalized oscillator states before chord projection.

For chord projection, include a stable normalized state:

\[
`\hat `{=tex}x_i=`\frac{x_i}{\sqrt{\epsilon+\operatorname{EMA}(x_i^2)}}`{=tex}
\]

The running statistic must be detached or updated in a controlled way to
avoid unintended long gradient paths. Log amplitude distributions by
frequency quantile.

### 4.7 Numerical integration and time-scale configuration

Use semi-implicit Euler-Cromer:

\[ v^{(k+1)}=v^{(k)}+`\Delta `{=tex}t,a\^{(k)} \]

\[ x^{(k+1)}=x^{(k)}+`\Delta `{=tex}t,v\^{(k+1)} \]

Define token duration:

\[ `\Delta `{=tex}t\_{`\text{token}`{=tex}}=S`\Delta `{=tex}t \]

where `S` is the number of integration substeps per token.

Configure frequencies in relation to token duration. The initial
experimental target is:

\[
`\omega`{=tex}*i`\Delta `{=tex}t*{`\text{token}`{=tex}}`\in[0.5,3.0]`{=tex}\]

This is a starting range to test, not a universal optimum.

For the undamped oscillator, Euler-Cromer has a stability condition
approximately:

\[ `\omega`{=tex}\_i`\Delta `{=tex}t\<2 \]

The implementation must validate the configured maximum
(`\omega`{=tex}\_i`\Delta `{=tex}t), and must use a safety margin below
the theoretical boundary. Damping and coupling can further affect
practical stability. A configuration that violates the selected safety
bound must fail fast with a clear error or warning according to
strictness settings.

Track: - maximum (`\omega`{=tex}\_i`\Delta `{=tex}t); - state norms; -
acceleration norms; - energy diagnostics; - NaN/Inf incidence.

Do not claim unconditional stability.

### 4.8 Energy diagnostic

For fixed symmetric nonnegative coupling (K), fixed (L), and no external
excitation, define:

\[ E=`\frac`{=tex}12v\^`\top `{=tex}v+
`\frac`{=tex}12x^`\top`{=tex}(`\Omega`{=tex}^2+`\kappa `{=tex}L)x \]

This is a diagnostic for the corresponding fixed-coupling linear system.
With positive damping, energy should generally decrease in the unforced
continuous-time system.

When input excitation is active or coupling changes over time, energy
need not decrease. Time-varying (L_t) can exchange energy with the
oscillator system. Tests must distinguish: 1. fixed coupling, unforced
damped system; 2. fixed coupling with input excitation; 3. time-varying
coupling.

Do not use the fixed-(L) energy expression to assert monotonic energy
decay in case 3.

### 4.9 Future extension: learned and context-dependent frequency dynamics

The v0.3.1 baseline retains a learned natural frequency \(\omega_i\) for each oscillator. This is a deliberate simplification for the first validated implementation, not a claim that oscillator frequencies must remain fixed.

A later experimental variant should investigate bounded, context-dependent effective frequencies:

\[
\omega_i^{\mathrm{eff}}(t)
=
\omega_{\min}
+
(\omega_{\max}-\omega_{\min})
\sigma\left(a_i+\Delta a_i(c_t)\right)
\]

where \(\Delta a_i(c_t)\) is a learned context-dependent modulation. The modulation network must be regularized or rate-limited so frequency changes do not become numerically abrupt.

For this variant:
- use \(\omega_i^{\mathrm{eff}}(t)\) consistently in stiffness and damping terms;
- recompute or update phase/frequency-dependent resonance compatibility at a defined cadence;
- specify whether modulation occurs once per token or at each integration substep;
- monitor frequency trajectories, rate of change, resonance distributions, and stability margins;
- compare against the fixed-frequency baseline under matched compute and training budgets.

The first implementation should **not** silently introduce dynamic frequencies into the baseline. Treat this as a separately switchable research variant after the fixed-frequency oscillator passes Phase 1 and the baseline learning experiments.

Because the oscillator state is represented by displacement and velocity, phase can be estimated from a normalized state representation. Any phase estimator must define its convention and handle near-zero amplitude, where phase is ill-conditioned. Phase-derived features must be tested for numerical stability.

### 4.10 Broader wave-interaction research directions

The architecture should not assume that pairwise harmonic affinity is the only useful interaction mechanism. Future variants may investigate:
- continuous frequency-distance kernels rather than a fixed list of ratios;
- multiple resonance bands per oscillator pair;
- phase-sensitive coupling;
- beat-frequency and envelope features;
- higher-order interactions among three or more oscillators;
- nonlinear coupling functions and learned interaction kernels.

These are research directions, not requirements for the first working implementation. Each must be introduced as an explicit ablation or model variant, with stability, complexity, and reproducibility tests. The baseline must remain available for controlled comparison.

## 5. Chord representation

### 5.1 Feature definitions

Use normalized oscillator states (`\hat `{=tex}x) and velocity features
(`\hat `{=tex}v).

For pairs (i\<j), define symmetric amplitude interaction:

\[ A\_{ij}=`\hat `{=tex}x_i`\hat `{=tex}x_j \]

and antisymmetric phase interaction:

\[
P\_{ij}=`\hat `{=tex}x_i`\hat `{=tex}v_j-`\hat `{=tex}x_j`\hat `{=tex}v_i
\]

Only the upper triangle (i\<j) is materialized. Do not create both
(A\_{ij}) and (A\_{ji}), or both signs of the antisymmetric feature.

The raw pair count is:

\[ N_p=N(N-1)/2 \]

The implementation must not build a dense (N`\times `{=tex}N)
pair-feature tensor and flatten both triangles.

### 5.2 Scalable projection

For small `N`, a dense projection may be used as a reference
implementation. For `N >= 256`, the default must use a scalable
projection, not a dense projection from approximately (O(N\^2)) features
to a fixed output dimension.

Implement at least one of: - low-rank factorized projection; -
random-feature projection with fixed seeded projection; - blockwise pair
aggregation followed by a learned projection.

Preferred initial design: blockwise or low-rank projection that can
stream pair blocks without materializing the full pair-feature vector.

The output chord representation
(c_t`\in`{=tex}`\mathbb{R}`{=tex}\^{d_c}) must have configurable
dimension. Log parameter count and peak memory for the chord module
independently.

Ablations must include: - no pairwise chord features; - amplitude
interactions only; - phase interactions only; - full chord
representation.

## 6. Selective persistent memory

### 6.1 Memory state

Let:

\[ m_t`\in`{=tex}`\mathbb{R}`{=tex}\^{d_m} \]

Memory is persistent across tokens within a sequence, but persistence
does not mean unbounded accumulation. The architecture must support
selective writing, erasing, and reading.

### 6.2 Write and erase gates

Compute gates from current chord features and previous memory:

\[ w_t=`\sigma`{=tex}(W_w\[c_t;m_t\]+b_w) \]

\[ e_t=`\sigma`{=tex}(W_e\[c_t;m_t\]+b_e) \]

Candidate memory content:

\[ `\tilde `{=tex}m_t=`\tanh`{=tex}(W_m\[c_t;m_t\]+b_m) \]

Update:

\[ m\_{t+1}=M`\tanh`{=tex}`\left`{=tex}(
`\frac{m_t\odot(1-e_t)+\eta w_t\odot\tilde m_t}{M}`{=tex}
`\right`{=tex}) \]

where `M` is a configurable memory bound and (`\eta`{=tex}) is the write
scale.

This smooth bounded update replaces hard clipping. It avoids the
zero-gradient region caused by hard clipping, although saturation can
still reduce gradients. Monitor memory saturation and gate
distributions.

### 6.3 Memory read and decoder path

Memory must be explicitly consumed. Define:

\[ r_t=`\sigma`{=tex}(W_r\[c_t;m_t\]+b_r) \]

\[ h_t=`\operatorname{LayerNorm}`{=tex}(W_c
c_t+W_m\^{read}(r_t`\odot `{=tex}m_t)) \]

\[ `\ell`{=tex}\_t=W_o h_t+b_o \]

\[ P(y\_{t+1})=`\operatorname{softmax}`{=tex}(`\ell`{=tex}\_t) \]

The exact dimensions must be declared in configuration. Avoid reusing
the same symbol for candidate-memory projection and memory-read
projection in code.

### 6.4 Memory diagnostics and ablations

Log: - mean and standard deviation of memory values; - fraction of
values near the bound; - write-gate and erase-gate distributions; -
memory read-gate distribution; - memory norm over sequence length.

Required ablations: - full selective memory; - memory disabled; - read
disabled; - write disabled; - erase disabled.

The memory-disabled baseline must remove the memory contribution to the
decoder and recurrent update, not merely zero the final logits.

## 7. State lifecycle and sequence boundaries

Define explicit APIs:

-   `initial_state(batch_size, device, dtype)` -- initializes `x`, `v`,
    `m`, and coupling EMA state.
-   `forward_chunk(tokens, state)` -- processes a chunk and returns
    logits plus updated state.
-   `detach_state(state)` -- detaches all recurrent tensors at
    truncated-BPTT boundaries.
-   `reset_state(state, mask)` -- selectively resets rows for completed
    or newly started sequences.

State reset rules: - reset at the beginning of independent documents; -
do not reset between contiguous chunks of the same document; - never
allow state leakage between unrelated batch examples; - support
variable-length batches with masks; - define whether coupling EMA state
is reset with the sequence (default: yes).

Tests must verify that resetting one batch row does not modify other
rows.

## 8. Training and truncated BPTT

Use truncated backpropagation through time (TBPTT).

-   Process sequences in chunks of configurable length.
-   Carry numerical state between chunks.
-   Detach all carried recurrent state at chunk boundaries.
-   Do not backpropagate through the entire document by default.
-   Gradient checkpointing may be applied within a token's oscillator
    integration or to selected token blocks, but must be benchmarked for
    compute-memory trade-offs.
-   Do not checkpoint a tensor whose recomputation would change
    stochastic behavior unless RNG state is handled correctly.

The coupling matrices are computed once per token and reused across the
token's substeps. Avoid retaining one dense coupling matrix per
integration substep.

For long sequences, profile activation memory as a function of: - number
of strings `N`; - chunk length; - batch size; - integration substeps; -
chord projection method.

## 9. Complexity and VRAM policy

### 9.1 Complexity risks

Dense coupling is (O(N\^2)) in memory and compute. Pairwise chord
features are also (O(N\^2)). These costs must be explicit in
configuration and benchmark output.

A dense FP32 (N`\times `{=tex}N) matrix requires (4N\^2) bytes: - N=32:
4 KiB; - N=64: 16 KiB; - N=128: 64 KiB; - N=256: 256 KiB; - N=512: 1
MiB; - N=1024: 4 MiB.

These are raw matrix sizes only. They do not include gradients,
autograd-saved tensors, optimizer states, temporary buffers, or batch
replication.

If a dense matrix is retained separately for every token in a chunk,
storage scales with chunk length. The implementation should avoid this
where possible by recomputation, checkpointing, or structured coupling.

### 9.2 Required scalability mechanisms

-   `K` and `L` computed once per token, reused across substeps.
-   TBPTT with state detachment at chunk boundaries.
-   Configurable gradient checkpointing.
-   Low-rank coupling gate.
-   Scalable chord projection for `N >= 256`.
-   Runtime VRAM measurement and peak-memory logging.
-   Automatic batch-size reduction only when enabled and logged.
-   Gradient accumulation as an alternative to increasing batch size.
-   CUDA OOM handling with a clear failed-attempt record.
-   Optional structured/sparse coupling for larger `N`.

### 9.3 Benchmark matrix

Provide benchmark configurations for:

`N = 32, 64, 128, 256, 512, 1024`

For each supported configuration, record: - parameter count; - batch
size and chunk length; - integration substeps; - peak allocated and
reserved VRAM; - tokens per second; - step time; - estimated or measured
FLOPs where available; - precision mode; - chord projection type; -
coupling representation.

Do not promise that every configuration fits on the target GPU. The
benchmark must discover feasible configurations empirically.

## 10. Model configurations

Provide named YAML configurations for: - `small`: N=32; - `medium`: N=64
or 128; - `large`: N=256; - `xlarge`: N=512; - `research_max`: N=1024,
experimental and potentially infeasible on the target laptop.

Each configuration must include: - embedding dimension; - number of
strings; - oscillator integration steps; - token duration and `dt`; -
frequency and damping initialization/bounds; - resonance parameters; -
coupling rank and EMA rate; - chord dimension and projection type; -
memory dimension and bound; - batch size and TBPTT chunk length; -
precision mode; - optimizer and learning-rate schedule; - seed; -
dataset and tokenizer settings.

Include `configs/experimental.yaml` for controlled research variants.
Avoid implicit defaults for parameters that materially change
architecture behavior.

## 11. Language modeling task

The initial language-modeling task is character-level or subword-level
next-token prediction on a small, documented corpus.

Record: - corpus source and license; - preprocessing and tokenizer; -
train/validation/test split; - vocabulary size; - sequence length; -
evaluation protocol; - random seed.

Report cross-entropy loss and perplexity where applicable. Do not
compare perplexity across different tokenizers or incompatible datasets
as if directly equivalent.

## 12. Experiment B: Associative recall

Define Experiment B as a reproducible associative-recall task.

### 12.1 Task format

Generate sequences containing key-value pairs followed by a query for
one previously presented key. The model must output the associated
value.

A sample abstract format:

`K1 V3 SEP K2 V1 SEP K3 V4 SEP QUERY K2 ANSWER V1`

Use a configurable vocabulary of keys and values, number of pairs, and
sequence length. Ensure train and test splits include both: -
in-distribution combinations; - held-out key-value pair combinations.

Document exact token IDs or tokenizer mapping in the generated dataset
metadata.

### 12.2 Metrics

Required metrics: - exact-match accuracy of the retrieved value; -
token-level cross-entropy; - accuracy by number of stored pairs; -
accuracy by query position and sequence length.

### 12.3 Baselines

Compare against: - GRU; - small Transformer encoder/decoder or causal
Transformer appropriate to the exact input-output format.

All models must receive identical examples, splits, tokenization, and
training/evaluation budgets. Report parameter count, estimated FLOPs,
wall-clock training time, wall-clock inference time, and peak VRAM.

## 13. Baselines and fairness

At minimum compare ChordNet with: - GRU baseline; - small causal
Transformer baseline.

Use two complementary comparison protocols:

1.  **Parameter-matched:** approximately matched trainable parameter
    counts.
2.  **Compute/time-aware:** report performance against measured training
    compute or wall-clock budget.

Do not present parameter matching alone as a fair comparison because
ChordNet may perform substantially more operations per parameter.

Keep optimizer family, data, splits, number of training tokens,
evaluation code, and random-seed policy consistent wherever possible.
Report deviations.

Run multiple seeds for final claims and report mean and variability.
Early exploratory runs may use one seed but must be labeled exploratory.

## 14. Experimental program

### Phase 1 -- Mathematical and numerical validation

-   oscillator integration tests;
-   frequency and damping positivity;
-   resonance symmetry;
-   coupling symmetry and nonnegativity;
-   Laplacian PSD checks on small matrices;
-   fixed-coupling energy diagnostic;
-   time-varying coupling diagnostic;
-   amplitude normalization checks;
-   NaN/Inf and stability tests.

### Phase 2 -- Minimal learning

-   small N configuration;
-   synthetic sequence task;
-   verify gradients through oscillator, chord, memory, and decoder;
-   compare memory-enabled and memory-disabled variants.

### Phase 3 -- Associative recall

-   implement Experiment B;
-   train GRU and Transformer baselines;
-   compare accuracy by memory load and sequence length;
-   inspect memory gates and saturation.

### Phase 4 -- Language modeling

-   train small language model;
-   compare baselines;
-   run ablations;
-   profile throughput and memory.

### Phase 5 -- Scaling

-   benchmark N=32 through N=1024;
-   identify feasible configurations;
-   test low-rank/sparse alternatives;
-   document quality versus compute and memory.

No phase should be declared successful solely because the code runs.
Each phase has explicit tests and measurable acceptance criteria.

## 15. Initialization

Define and document: - oscillator state initialization: default `x=0`,
`v=0`; - memory initialization: default `m=0`; - coupling EMA
initialization: default zero or first-gate initialization, selected
explicitly; - learned frequency initialization: configurable
distribution over the target token-scale range; - damping
initialization: configurable positive distribution; - linear-layer
initialization; - random seeds for Python, NumPy, and PyTorch, including
CUDA.

Avoid initializing all oscillator frequencies identically. Verify
initial frequency coverage and report it.

## 16. Project structure

``` text
chordnet/
├── pyproject.toml
├── README.md
├── configs/
│   ├── small.yaml
│   ├── medium.yaml
│   ├── large.yaml
│   ├── xlarge.yaml
│   ├── research_max.yaml
│   └── experimental.yaml
├── src/
│   └── chordnet/
│       ├── __init__.py
│       ├── model.py
│       ├── oscillator.py
│       ├── resonance.py
│       ├── coupling.py
│       ├── chord.py
│       ├── memory.py
│       ├── decoder.py
│       ├── state.py
│       ├── training.py
│       ├── data.py
│       └── metrics.py
├── tests/
│   ├── test_oscillator.py
│   ├── test_resonance.py
│   ├── test_coupling.py
│   ├── test_chord.py
│   ├── test_memory.py
│   ├── test_state.py
│   ├── test_checkpoint.py
│   └── test_model.py
├── experiments/
│   ├── associative_recall.py
│   ├── language_model.py
│   ├── benchmark_scaling.py
│   └── run_ablations.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── profile.py
└── outputs/
```

The package initializer must be a real `__init__.py` file. Do not split
or format the filename as Markdown emphasis.

## 17. Testing requirements

### 17.1 Unit tests

-   positive frequency and damping;
-   resonance symmetry and finite values;
-   symmetric, nonnegative coupling;
-   zero coupling diagonal;
-   Laplacian symmetry and PSD within tolerance;
-   oscillator integration finite values;
-   fixed-coupling energy behavior in a controlled unforced test;
-   chord pair indexing uses only `i < j`;
-   chord projection output shape and gradient flow;
-   memory update remains bounded and differentiable;
-   memory read affects decoder output;
-   each memory ablation changes the intended path;
-   state reset is row-selective;
-   state detachment blocks gradients across chunk boundaries;
-   dtype policy is respected.

### 17.2 Checkpoint tests

`test_checkpoint.py` must verify: - model and optimizer state
save/load; - recurrent state save/load where supported; - configuration
and random-seed metadata are saved; - resumed training produces finite
loss; - checkpoint compatibility errors are clear.

### 17.3 Integration tests

-   one training step on CPU;
-   one training step on CUDA when available;
-   one chunk followed by a second chunk with carried state;
-   reset between unrelated documents;
-   small associative-recall batch end-to-end;
-   benchmark output includes required hardware and memory fields.

## 18. Logging and reproducibility

Every run must save: - resolved YAML configuration; - git commit hash if
available; - dependency versions; - hardware metadata; - random seeds; -
training and validation metrics; - throughput and peak VRAM; - model
parameter count; - failure details, including OOM events; - checkpoint
paths.

Use structured JSONL or CSV metrics. Keep raw logs and summarized
results separate. Never overwrite a previous experiment directory.

## 19. Deliverables

The implementation is complete only when it includes: 1. runnable
PyTorch model; 2. documented configuration files; 3. unit and
integration tests; 4. associative-recall experiment; 5.
language-modeling experiment; 6. GRU and Transformer baselines; 7.
scaling benchmark; 8. profiling and reproducibility metadata; 9. README
with setup and execution instructions; 10. an experiment report that
distinguishes measured results from hypotheses.

## 20. Implementation instructions

Implement incrementally. Do not build all phases at once.

First inspect the specification and produce: - a concise implementation
plan; - a list of ambiguities or contradictions still requiring
decisions; - a proposed module breakdown; - a test plan for Phase 1.

Then implement Phase 1 only. Run its tests and report actual outputs. Do
not proceed to Phase 2 until Phase 1 tests pass and the numerical
assumptions are documented.

Do not invent benchmark values, claim tests passed without running them,
or silently change equations. If an implementation decision is
necessary, document the decision and its consequences before proceeding.

The role label "Senior ML Research Engineer" is not required. The
implementation quality, explicit tests, and reproducible evidence are
the requirements.
