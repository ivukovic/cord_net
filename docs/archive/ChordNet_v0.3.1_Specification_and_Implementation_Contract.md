# ChordNet v0.3.1

## Specification and Implementation Contract

**Status:** Research specification and binding implementation contract\
**Version:** 0.3.1\
**Date:** 2026-12-12\
**Architecture:** ChordNet -- Sound-Inspired Harmonic Neural Architecture

**This document is the single source of truth.** The code (`src/chordnet`), the
configuration files (`configs/*.yaml`) and the tests (`tests/`) implement exactly
the mathematical contracts stated here. Any change to an equation, state, default
or invariant is first made here, then in code, config and tests in the same commit.
Supporting documents (`docs/`) record evidence and history; they do not define
contracts.

------------------------------------------------------------------------

## 1. Purpose and research stance

### 1.1 Foundational principle: sound, vibration, and wave interactions

ChordNet is a **sound-inspired computational architecture** grounded in vibration,
frequency, phase, resonance, interference, and nonlinear wave interactions. The
guitar, strings, chords, and musical terminology are explanatory metaphors only.
They are not physical or musical constraints on the architecture.

The research objective is not to imitate a musical instrument or reproduce
conventional music theory. ChordNet must be free to explore vibrational
relationships and emergent dynamic patterns that have no direct equivalent in
human music, hearing, or acoustic instruments.

The architecture should investigate, where mathematically useful:

- harmonic and inharmonic frequency relationships;
- multiple and context-dependent resonance peaks;
- phase synchronization and phase drift;
- constructive and destructive interference;
- beat frequencies and amplitude modulation;
- nonlinear oscillator coupling;
- dynamic frequency interactions and emergent synchronization;
- self-organizing frequency structures.

Do not restrict resonance ratios to conventional musical intervals. The finite
harmonic-ratio set of the baseline resonance module (§4.3) is an initial
experimental mechanism, not a definition of resonance and not a permanent
architectural limit. It is implemented as one configurable `resonance.kind`
behind a resonance interface with a tested contract, so that alternative
continuous, learned, multi-peak, or data-driven compatibility functions can be
evaluated.

The word *chord* refers to a joint vibrational state or interaction pattern among
multiple oscillators. It does not imply a musical chord, a fixed number of notes,
or a relationship recognizable by human listeners.

### 1.2 Research stance

ChordNet investigates whether information processing based on interacting dynamic
oscillators, harmonic relationships, chord representations, and persistent
selective memory can provide useful alternatives or complements to conventional
sequence models.

This document defines an implementable, testable architecture. It does **not**
claim that ChordNet is superior to GRU, LSTM, or Transformer models. Such claims
require controlled experiments.

The implementation must prioritize: 1. mathematical correctness; 2. numerical
stability; 3. bounded and usable memory; 4. computational and memory scalability;
5. reproducible experiments; 6. fair baseline comparisons.

Do not fabricate results, benchmark numbers, or claims. Every reported result must
come from an executed experiment with recorded configuration, seed, hardware, and
software versions.

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $N$ | number of oscillators ("strings") |
| $B$ | batch size |
| $e_t \in \mathbb{R}^{E}$ | token embedding |
| $g_t = [e_t;\ \hat x_{t-1}] \in \mathbb{R}^{E+N}$ | **gate context** (input of the coupling gate and of any frequency modulation) |
| $c_t \in \mathbb{R}^{d_c}$ | **chord representation** (output of §5); never an input of the gate |
| $m_t \in \mathbb{R}^{d_m}$ | persistent memory before the write of token $t$ |
| $\epsilon^{\text{erase}}_t$ | memory erase gate (code: `erase`); distinct from $e_t$ |
| $h = \Delta t$ | integration substep; $S$ substeps per token |

## 2. Hardware and software environment

### 2.1 Target hardware

Primary development target: laptop with NVIDIA GeForce RTX 5070 Laptop GPU. Do not
hard-code VRAM capacity. Detect it at runtime.

At startup, record: GPU name and compute capability; total and currently free VRAM;
CUDA and cuDNN versions; PyTorch version; CPU model and system RAM; selected
precision mode.

The model must support CUDA and CPU fallback. CUDA OOM must be caught at the
training orchestration level, logged, and handled by reducing batch size or
sequence length where configured. Do not silently skip failed experiments.

Device choice is an empirical matter: for small $N$ the per-token loop is
kernel-launch bound and CPU may be faster than CUDA. Record the device used.

### 2.2 Numerical precision

- Keep oscillator states `x`, `v`, persistent memory `m`, the amplitude statistics
  `x_ema`, `v_ema` and the coupling state `gate_ema` in FP32.
- Keep sensitive accumulations, energy diagnostics, Laplacian construction, the
  coupling Gram matrix, and stability calculations in FP32 (diagnostics may use FP64).
- Use BF16 autocast for eligible linear layers and projections when supported
  (CUDA with BF16 support). Otherwise run FP32 and record the resolved mode.
- FP16 may be offered as an optional fallback, with gradient scaling.
- Never allow autocast to silently downcast persistent state updates.
- Tests assert state dtypes.

### 2.3 Dependencies

Declare all runtime and development dependencies in `pyproject.toml`. At minimum:
`torch`, `numpy`, `PyYAML`, `pytest`, `tqdm`, `matplotlib`. `psutil` is optional
(profiling extra) and used for system-RAM metadata when installed. Record exact
versions in experiment outputs.

## 3. Architecture overview

For each token $t$, ChordNet performs:

1. token embedding $e_t$;
2. input excitation $u_t = U e_t$;
3. dynamic coupling $K_t$ from the gate context $g_t = [e_t;\ \hat x_{t-1}]$,
   **once per token**;
4. oscillator integration over $S$ substeps with $K_t$ fixed;
5. amplitude normalization, chord feature construction and projection to $c_t$;
6. memory read from $m_t$, then memory write/erase producing $m_{t+1}$;
7. decoder projection to vocabulary logits.

The recurrent state carried between tokens is
`x, v, m, x_ema, v_ema, gate_ema, gate_ready`. Its initialization, row reset,
and chunk-boundary behavior are defined in §7.

## 4. Mathematical model

### 4.1 Oscillator parameters

For $N$ oscillators, $x_t, v_t \in \mathbb{R}^N$ are displacement and velocity.
Each oscillator has a learned natural frequency $\omega_i$ and damping $\zeta_i$:

$$\omega_i = \omega_{\min} + (\omega_{\max} - \omega_{\min})\,\sigma(a_i),
\qquad \omega_{\max} = \alpha\,\frac{2}{\Delta t},\quad 0 < \alpha < 1$$

$$\zeta_i = \zeta_{\min} + \operatorname{softplus}(d_i)$$

- $\sigma$ is the logistic sigmoid. The cap holds for every parameter value, so
  $\omega_i \Delta t \le 2\alpha$ during training, not only at initialization.
- Default $\alpha = 0.8$ (config `omega_max_factor`). With $\Delta t = 0.005$:
  $\omega_{\max} = 320$, $\omega_{\max}\Delta t = 1.6$.
- $\zeta_i$ has no upper bound in v0.3.1 (see §4.7 and Appendix A).
- Initialization: §15. Log the distribution of learned frequencies and damping
  during training to detect collapse or pathological concentration.

### 4.2 Input excitation and coupling force

Let $U(e_t) \in \mathbb{R}^N$ be the learned input projection. The force is

$$F_t = s \odot \tanh(U e_t) - \kappa L_t x$$

with the excitation scale $s$ from §4.6.

**Important:** the linear coupling term stays outside `tanh`. Do not implement
`tanh(U(e) - κLx)`. Keeping the coupling linear preserves the Laplacian structure
and the fixed-coupling energy analysis (§4.8).

### 4.3 Natural resonance compatibility

#### 4.3.1 Resonance interface (contract for every kind)

A resonance model maps frequencies to a compatibility matrix:

$$R = \mathcal{R}(\omega),\qquad \omega \in \mathbb{R}^N_{>0},\ R \in \mathbb{R}^{N\times N}$$

Every implementation must satisfy, and `tests/test_resonance_contract.py` checks
for every implemented kind:

1. symmetry $R_{ij} = R_{ji}$;
2. zero diagonal $R_{ii} = 0$;
3. finite values (no NaN/Inf), including extreme and equal frequencies;
4. range $0 \le R_{ij} \le 1$;
5. equal frequencies give equal affinity for every pair, at least as large as
   any pair with a ratio strictly between 1 and 2;
6. ratio invariance: $R$ for ratio $q$ equals $R$ for ratio $1/q$;
7. permutation equivariance;
8. differentiability with respect to $\omega$ (finite, nonzero gradients);
9. determinism for fixed parameters;
10. FP32 output under autocast.

#### 4.3.2 Configuration and kinds

```yaml
resonance:
  kind: harmonic_baseline        # harmonic_baseline | continuous_kernel | learned
  harmonic_ratios: [1, 2, 3, 4, 5]
  temperature: 0.05              # tau_r
  sigma: 0.2                     # initial value of the learnable bandwidth sigma_r
  sigma_min: 0.001               # floor of sigma_r
```

| kind | status in v0.3.1 |
|---|---|
| `harmonic_baseline` | implemented (§4.3.3) |
| `continuous_kernel` | declared; continuous function of frequency distance; **not implemented** |
| `learned` | declared; learned compatibility; **not implemented** |

Building a declared but unimplemented kind raises `NotImplementedError` naming
the kind. Unknown kinds are rejected by configuration validation. There is no
silent fallback to another model.

#### 4.3.3 `harmonic_baseline`

Symmetric ratio set, deduplicated ($|H_s| = 9$ for the default):

$$H_s = H \cup \{1/q : q \in H\}$$

Soft-min distance with offset (implemented with `logsumexp`):

$$d_{ij} = -\tau_r \log \sum_{q \in H_s} \exp\!\left(-\frac{\left|\log(\omega_i/\omega_j) - \log q\right|}{\tau_r}\right) + \tau_r \log|H_s|$$

Affinity with learnable bandwidth:

$$R_{ij} = \exp(-d_{ij}/\sigma_r),\qquad \sigma_r = \sigma_{\min} + \operatorname{softplus}(s_\sigma),\qquad R_{ii} = 0$$

Properties: since the soft-min is at most $\tau_r \log|H_s|$ below the hard minimum,
$d_{ij} \ge 0$ and $R_{ij} \in (0, 1]$. For an exact harmonic ratio
$d_{ij} \approx \tau_r \log|H_s|$, so the attainable maximum is
$R \approx \exp(-\tau_r\log|H_s|/\sigma_r) \approx 0.58$ for the defaults, not 1.
This scale is absorbed by $\kappa$ and the gate. It is a known property of the
baseline (Appendix A). The result is symmetrized ($\tfrac12(R + R^\top)$) to
remove rounding asymmetry.

$R$ depends only on parameters. It is computed once per forward chunk.

### 4.4 Dynamic low-rank coupling

Gate embeddings come from the gate context $g_t = [e_t;\ \hat x_{t-1}]$, where
$\hat x_{t-1}$ is the normalized displacement of the previous token (§4.6). The gate
never uses the chord of the current token, which is not yet computed.

$$q(g_t) = \operatorname{reshape}(W_q g_t + b_q) \in \mathbb{R}^{N \times r},\quad r \ll N$$

$$G^*_t = \sigma\!\left(b_0 + q\,q^\top/\sqrt{r}\right)$$

A dense learned $N \times N$ bias is not permitted except as an explicitly selected
small-model ablation.

**Rate-limited EMA, a single equation with a single state:**

$$G_t = G_{t-1} + \operatorname{clip}\!\left((1-\rho)\,(G^*_t - G_{t-1}),\ -\delta_G,\ \delta_G\right),\qquad 0 \le \rho < 1$$

- `max_gate_delta: null` means no clip (plain EMA step).
- **first_gate initialization:** for a row with `gate_ready = False`,
  $G_{t-1} := G^*_t$, hence $G_t = G^*_t$ (§7).
- Change bound: because $G, G^* \in [0,1]$ and $R \le 1$,
  $|K_{t,ij} - K_{t-1,ij}| \le \min(1-\rho,\ \delta_G)$ elementwise for fixed $R$.

Coupling and Laplacian:

$$K_t = R \odot G_t \odot (1 - I),\qquad D_{ii} = \sum_j K_{t,ij},\qquad L_t = D - K_t$$

Invariants (tested): $K_t = K_t^\top$, $K_{t,ii} = 0$, $0 \le K_{t,ij} \le 1$,
$L_t$ symmetric positive semidefinite.

**Lifecycle rule:** compute $K_t$ once per token and reuse it for all $S$ substeps.
$L_t x$ is computed as $D x - K_t x$ without materializing $L_t$.

### 4.5 Oscillator dynamics

$$\ddot x + 2 Z \Omega \dot x + \Omega^2 x = s \odot \tanh(U e_t) - \kappa L_t x$$

with $\Omega = \operatorname{diag}(\omega)$ and $Z = \operatorname{diag}(\zeta)$.
Equivalently,

$$a = s \odot \tanh(U e_t) - 2 Z\Omega v - \Omega^2 x - \kappa L_t x$$

Use this decomposition consistently. Do not apply damping or stiffness twice.

### 4.6 Amplitude normalization

Excitation scaling (config `excitation_scaling`):

$$s_i = \begin{cases} 1 & \texttt{none} \\ \operatorname{clip}(\omega_i^2,\ s_{\min},\ s_{\max}) & \texttt{omega2 (default)} \end{cases}$$

Without scaling the static displacement scales as $F/\omega^2$, so low-frequency
oscillators dominate. This is an experimental choice; compare at least
`none`, `omega2`, and normalized states before the chord projection.

Normalized states for the chord and for the gate context, one EMA per batch row
and per oscillator, updated from detached values:

$$\nu^x_t = \mu\,\nu^x_{t-1} + (1-\mu)\,\operatorname{sg}(x_t)^2,\qquad \hat x_t = \frac{x_t}{\sqrt{\epsilon + \nu^x_t}}$$

and identically for $v$ ($\nu^v$, $\hat v$). State fields: `x_ema` $=\nu^x$,
`v_ema` $=\nu^v$. Defaults: $\mu = 0.99$, $\epsilon = 10^{-6}$. $\epsilon$ is a floor:
amplitudes with $x^2 \lesssim \epsilon$ are not amplified. The gate context uses
$\hat x_{t-1} = x_{t-1}/\sqrt{\epsilon + \nu^x_{t-1}}$, which equals the normalizer
output of token $t-1$; no extra state is stored. Log amplitude distributions by
frequency quantile.

### 4.7 Numerical integration and stability

Semi-implicit Euler-Cromer with $h = \Delta t$, $S$ substeps per token, $K_t$ fixed:

$$v^{(k+1)} = v^{(k)} + h\,a^{(k)},\qquad x^{(k+1)} = x^{(k)} + h\,v^{(k+1)},\qquad \Delta t_{\text{token}} = S\,\Delta t$$

Initial frequency range relative to token duration (a starting point, not an
optimum): $\omega_i \Delta t_{\text{token}} \in [0.5, 3.0]$. Defaults
$\Delta t = 0.005$, $S = 16$, $\Delta t_{\text{token}} = 0.08$, $\omega \in [6.25, 37.5]$
at initialization.

**The frequency cap alone is not a stability guarantee.** $\omega_{\max}\Delta t < 2$
is the undamped, uncoupled scalar bound. Stability is assessed on the coupled,
damped system:

1. **Coupled stiffness, worst case at construction.** Let $A = \Omega^2 + \kappa L$.
   By Weyl's inequality and $0 \le K_{ij} \le 1$:
   $$\lambda_{\max}(A) \le \omega_{\max}^2 + 2\kappa(N-1)$$
   Required: $\sqrt{\omega_{\max}^2 + 2\kappa(N-1)}\;\Delta t < 2\beta$, with
   $\alpha \le \beta < 1$ (config `coupled_stability_factor`, default 0.95, limit 1.9).
   Violation raises (strict) or warns (non-strict).
2. **Coupled stiffness, exact at runtime.** For the current $K_t$:
   $\omega_{\text{eff}}\Delta t = \sqrt{\lambda_{\max}(\Omega^2 + \kappa L_t)}\;\Delta t < 2\beta$,
   using the symmetric eigensolver (FP64).
3. **Damped integrator, exact at runtime.** One substep is $z \mapsto M z$ with
   $z = [x; v]$, $C = 2Z\Omega$:
   $$M = \begin{bmatrix} I - h^2 A & h\,(I - hC) \\ -hA & I - hC \end{bmatrix},\qquad \text{required } \rho(M) < 1$$
   For a scalar mode this is the Jury condition $(\omega h)^2 + 4\zeta\,\omega h < 4$,
   i.e. $\omega h < 2(\sqrt{\zeta^2+1} - \zeta)$. Damping **lowers** the admissible
   $\omega h$: at the cap $\omega h = 1.6$ the mode is unstable for $\zeta > 0.225$.
4. **Time-varying coupling.** Frozen-matrix stability (items 2-3) does not imply
   stability of the time-varying system. The rate limiter bounds the per-token
   change ($|\Delta K| \le \min(1-\rho, \delta_G)$, §4.4), hence
   $\|\Delta L_t\|_2 \le 2(N-1)\min(1-\rho,\delta_G)$. Track
   $\max|K_t - K_{t-1}|$, $\omega_{\text{eff}}\Delta t$ and $\rho(M)$ over sequences,
   plus state norms, acceleration norms, energy diagnostics and NaN/Inf incidence.

Code: `OscillatorBank.stability_diagnostics(K)` returns
`omega_eff_dt, coupled_limit, spectral_radius, stable`;
`check_runtime_stability(K)` applies the strictness setting.

Do not claim unconditional stability.

### 4.8 Energy diagnostic

For fixed symmetric nonnegative $K$ and no external excitation:

$$E = \tfrac12 v^\top v + \tfrac12 x^\top(\Omega^2 + \kappa L)x$$

With positive damping $E$ decreases in the unforced continuous-time system.
Euler-Cromer conserves a nearby shadow energy, so the discrete $E$ may oscillate
slightly while decaying. With input excitation or time-varying $L_t$, energy need
not decrease. Tests distinguish: 1. fixed coupling, unforced, damped; 2. fixed
coupling with input; 3. time-varying coupling. Do not assert monotonic decay in case 3.

### 4.9 Future extension: context-dependent frequency dynamics

The v0.3.1 baseline keeps a learned, context-independent $\omega_i$. A later,
separately switchable variant may use

$$\omega^{\text{eff}}_i(t) = \omega_{\min} + (\omega_{\max}-\omega_{\min})\,\sigma\!\left(a_i + \Delta a_i(g_t)\right)$$

where $\Delta a_i$ is a learned modulation of the **gate context**
$g_t = [e_t;\ \hat x_{t-1}]$, never of the current token's chord. For this variant:

- modulate once per token (consistent with the coupling lifecycle);
- use $\omega^{\text{eff}}$ consistently in stiffness, damping, excitation scaling
  and resonance;
- recompute $R$ when $\omega^{\text{eff}}$ changes (once per token);
- regularize or rate-limit $\Delta a_i$; monitor frequency trajectories, rate of
  change, resonance distributions and the §4.7 margins;
- compare against the fixed-frequency baseline under matched compute and budgets.

Do not introduce dynamic frequencies into the baseline silently.

Phase can be estimated from the normalized state. Any phase estimator must define
its convention and handle near-zero amplitude, where phase is ill-conditioned, and
must be tested for numerical stability.

### 4.10 Broader wave-interaction research directions

Future variants may investigate: continuous frequency-distance kernels; multiple
resonance bands per pair; phase-sensitive coupling; beat-frequency and envelope
features; higher-order interactions among three or more oscillators; nonlinear
coupling functions and learned interaction kernels.

These are not requirements for the first implementation. Each is introduced as an
explicit ablation or variant with stability, complexity and reproducibility tests.
The baseline stays available for controlled comparison. New resonance functions
enter as new `resonance.kind` values and must pass §4.3.1.

## 5. Chord representation

### 5.1 Feature definitions

From the normalized states $\hat x, \hat v$ (§4.6), for pairs $i < j$ only:

$$A_{ij} = \hat x_i \hat x_j,\qquad P_{ij} = \hat x_i \hat v_j - \hat x_j \hat v_i$$

Feature vector $f_t = [\hat x,\ \hat v,\ A,\ P]$ of length $2N + 2N_p$ with
$N_p = N(N-1)/2$. Only the upper triangle is materialized; a dense $N \times N$
pair tensor is never built.

### 5.2 Projection

$c_t = W_c f_t + b_c \in \mathbb{R}^{d_c}$, $d_c$ configurable.

- v0.3.1: a dense projection is used for $N \le 255$ only. For $N \ge 256$ the model
  raises `NotImplementedError` until a scalable projection (low-rank factorized,
  seeded random features, or blockwise streaming aggregation) is implemented in
  the scaling phase.
- Log parameter count and peak memory of the chord module independently.

Ablations (`chord.features`): `full` (A and P), `amplitude` (A only), `phase`
(P only), `none` (no pairwise features).

## 6. Selective persistent memory

### 6.1 Memory state

$m_t \in \mathbb{R}^{d_m}$ persists across tokens within a sequence. Persistence does
not mean unbounded accumulation: the memory supports selective writing, erasing
and reading.

### 6.2 Write and erase

With $z_t = [c_t;\ m_t]$:

$$w_t = \sigma(W_w z_t + b_w),\qquad \epsilon^{\text{erase}}_t = \sigma(W_\epsilon z_t + b_\epsilon),\qquad \tilde m_t = \tanh(W_{\tilde m} z_t + b_{\tilde m})$$

$$m_{t+1} = M \tanh\!\left(\frac{m_t \odot (1 - \epsilon^{\text{erase}}_t) + \eta\, w_t \odot \tilde m_t}{M}\right)$$

$M$ is the bound and $\eta$ the write scale. The smooth bound replaces hard
clipping; saturation can still reduce gradients, so monitor it. Initialization of
$b_\epsilon$: §15.

### 6.3 Read and decoder

The decoder reads the memory **before** the current token's write:

$$r_t = \sigma(W_r z_t + b_r),\qquad h_t = \operatorname{LayerNorm}\!\left(W^{\text{dec}}_c c_t + W^{\text{read}}(r_t \odot m_t)\right)$$

$$\ell_t = W_o h_t + b_o,\qquad P(y_{t+1}) = \operatorname{softmax}(\ell_t)$$

$m_{t+1}$ becomes visible to token $t+1$. Code names: `candidate` ($W_{\tilde m}$),
`read_gate` ($W_r$), `from_memory` ($W^{\text{read}}$); they are distinct.

### 6.4 Diagnostics and ablations

Log: mean and standard deviation of memory values; fraction near the bound;
write, erase and read gate distributions; memory norm over sequence length.

Ablations (`memory.mode`):

| mode | read path in decoder | update |
|---|---|---|
| `full` | yes | write and erase |
| `disabled` | removed (layer absent) | none; $m$ stays at its initial value |
| `no_read` | removed (layer absent) | write and erase |
| `no_write` | yes | $w_t = 0$ |
| `no_erase` | yes | $\epsilon^{\text{erase}}_t = 0$ |

Removing a path means the layer does not exist, not that its output is zeroed.

## 7. State lifecycle and sequence boundaries

APIs:

- `model.initial_state(batch_size, device)`: all fields per the table below. Float
  fields are always FP32 (§2.2).
- `model.forward_chunk(tokens, state) -> (logits, state)`.
- `detach_state(state)`: detaches every tensor at a TBPTT boundary.
- `reset_state(state, mask)`: resets rows where `mask` (B,) is True; other rows are
  bit-for-bit unchanged.

| field | shape | initialization | row reset | chunk boundary |
|---|---|---|---|---|
| `x` | (B, N) | 0 | 0 | carried, detached |
| `v` | (B, N) | 0 | 0 | carried, detached |
| `m` | (B, $d_m$) | 0 | 0 | carried, detached |
| `x_ema` | (B, N) | 1 | 1 | carried, detached |
| `v_ema` | (B, N) | 1 | 1 | carried, detached |
| `gate_ema` | (B, N, N) | unallocated (`None`) | values kept, row marked not ready | carried, detached |
| `gate_ready` | (B,) bool | False | False | carried |

Rules:

- `gate_ready = False` means the row takes $G_{t-1} := G^*_t$ on its next token
  (first_gate, §4.4); after any processed token all rows are ready. A reset never
  zeroes the gate permanently.
- Reset at the beginning of independent documents; do not reset between contiguous
  chunks of the same document.
- Never leak state between unrelated batch rows.
- Variable-length batches with masks: required by the language-modeling phase;
  not implemented in v0.3.1.

Tests verify: row-selective reset of every field; non-finite rows are cleared by a
reset; detach blocks gradients; a chunked forward equals the unchunked forward; a
reset row reproduces a fresh start.

## 8. Training and truncated BPTT

- Process sequences in chunks of configurable length; carry state between chunks;
  detach all carried state at chunk boundaries; do not backpropagate through the
  whole document by default.
- v0.3.1 `forward_tbptt` keeps all chunk graphs until backward and therefore suits
  short synthetic sequences only. Long documents require per-chunk backward
  (language-modeling phase).
- Gradient checkpointing may be applied within a token's integration or to token
  blocks, but must be benchmarked. Do not checkpoint stochastic computations unless
  RNG state is handled.
- $K_t$ is computed once per token; never retain one dense $K$ per substep.
- Profile activation memory against $N$, chunk length, batch size, substeps and
  chord projection method.

## 9. Complexity and VRAM policy

### 9.1 Complexity risks

Dense coupling, the `gate_ema` state and pairwise chord features are $O(N^2)$. A dense
FP32 $N\times N$ matrix needs $4N^2$ bytes per batch row (N=32: 4 KiB; 64: 16 KiB;
128: 64 KiB; 256: 256 KiB; 512: 1 MiB; 1024: 4 MiB), excluding gradients,
autograd-saved tensors, optimizer states and temporaries.

`gate_ema` is a dense (B, N, N) state in v0.3.1, kept for small configurations. It is
re-evaluated for $N \ge 1024$ (alternative: EMA over the low-rank factors). Do not
optimize for untested sizes.

### 9.2 Required scalability mechanisms

$K$ once per token; TBPTT with detachment; configurable gradient checkpointing;
low-rank gate; scalable chord projection for $N \ge 256$; runtime VRAM measurement and
peak logging; automatic batch-size reduction only when enabled and logged; gradient
accumulation; CUDA OOM handling with a failed-attempt record; optional
structured/sparse coupling for larger $N$.

### 9.3 Benchmark matrix

Benchmark $N = 32, 64, 128, 256, 512, 1024$. Record parameter count; batch size and
chunk length; substeps; peak allocated and reserved VRAM; tokens per second; step
time; FLOPs where available; precision mode; device; chord projection type;
coupling representation. Feasibility is discovered empirically.

## 10. Model configurations

Named YAML configurations: `small` (N=32), `medium` (N=64 or 128), `large` (N=256),
`xlarge` (N=512), `research_max` (N=1024, potentially infeasible), and
`experimental.yaml` for controlled variants.

Every configuration states explicitly (no implicit defaults for architecture
fields):

- `model`: `vocab_size`, `embed_dim`, `decoder_dim`;
- `model.oscillator`: `num_strings`, `dt`, `substeps`, `omega_token_init`,
  `omega_min`, `omega_max_factor` ($\alpha$), `coupled_stability_factor` ($\beta$),
  `zeta_init`, `zeta_min`, `kappa`, `excitation_scaling`, `excitation_scale_bounds`,
  `stability_strict`, `amp_ema_momentum`, `amp_eps`;
- `model.resonance`: `kind`, `harmonic_ratios`, `temperature`, `sigma`, `sigma_min`;
- `model.coupling`: `context_dim` (must equal `embed_dim + num_strings`), `rank`,
  `bias` ($b_0$), `ema_rho`, `max_gate_delta`;
- `model.chord`: `dim`, `features`;
- `model.memory`: `dim`, `bound`, `write_scale`, `mode`;
- `train`: device, precision, batch size, chunk length, steps, optimizer settings,
  gradient clip, evaluation cadence; `seed`; task or dataset settings.

Validation fails with a clear error on inconsistent values (e.g. an initial
frequency range outside $(\omega_{\min}, \omega_{\max})$).

## 11. Language modeling task

Initial corpus: **Tiny Shakespeare, character level**. It is an initial experimental
corpus for fast iteration, not a benchmark of language ability.

Record: corpus source and license; preprocessing and tokenizer; train/validation/test
split; vocabulary size; sequence length; evaluation protocol; random seed. Report
cross-entropy and perplexity. Do not compare perplexity across tokenizers or datasets.

## 12. Experiment B: Associative recall

### 12.1 Task format

Sequences of key-value pairs followed by a query for one presented key; the model
outputs the associated value. Abstract format:
`K1 V3 SEP K2 V1 SEP K3 V4 SEP QUERY K2 ANSWER V1`.

Configurable key/value vocabularies, number of pairs and sequence length. Train and
test splits include in-distribution combinations and held-out key-value
combinations. Exact token IDs are written to dataset metadata.

### 12.2 Metrics

Exact-match accuracy of the retrieved value; token-level cross-entropy; accuracy by
number of stored pairs; accuracy by query position and sequence length.

### 12.3 Baselines

GRU; small causal Transformer appropriate to the format. Identical examples, splits,
tokenization and budgets. Report parameter count, estimated FLOPs, wall-clock
training and inference time, and peak VRAM.

## 13. Baselines and fairness

At minimum: GRU and small causal Transformer. Two protocols: (1) parameter-matched;
(2) compute/time-aware. Parameter matching alone is not a fair comparison because
ChordNet performs many operations per parameter. Keep optimizer family, data,
splits, training tokens, evaluation code and seed policy consistent; report
deviations. Final claims use multiple seeds with mean and variability; single-seed
runs are labeled exploratory.

## 14. Experimental program

No phase is declared successful because the code runs. Each phase has explicit
tests and measurable acceptance criteria.

### Phase 1 -- Mathematical and numerical validation

Oscillator integration (including an analytic damped-oscillator comparison);
frequency cap and damping positivity; resonance contract (§4.3.1); coupling
symmetry, nonnegativity, zero diagonal, rate-limit bound; Laplacian PSD; energy
cases 1-3; amplitude scaling and normalization; stability checks of §4.7
(construction bound, exact spectrum, damped spectral radius against scalar theory);
NaN/Inf tests.

### Phase 2 -- Minimal learning

- configuration `small` (N=32);
- synthetic task **delayed recall**: sequence `[key, d_1, ..., d_D, QUERY]`, target
  `key` at the QUERY position; keys `0..S-1`, distractors `S..S+R-1`, `QUERY = S+R`,
  loss and accuracy at the QUERY position only; chance accuracy $1/S$;
- verify gradients through oscillator, resonance, coupling, chord, memory, decoder;
- compare `memory.mode = full` and `disabled` for several delays $D$.

### Phase 3 -- Associative recall

Experiment B; GRU and Transformer baselines; accuracy by memory load and sequence
length; memory gate and saturation inspection; runtime stability diagnostics (§4.7)
logged during training.

### Phase 4 -- Language modeling

Small character-level model on Tiny Shakespeare; baselines; ablations (§5.2, §6.4,
§4.6); throughput and memory profiling; checkpointing.

### Phase 5 -- Scaling

Benchmark N=32..1024; feasible configurations; scalable chord projection;
low-rank/sparse coupling and `gate_ema` alternatives; quality versus compute and
memory.

## 15. Initialization

| item | initialization |
|---|---|
| `x`, `v` | 0 |
| `m` | 0 |
| `x_ema`, `v_ema` | 1 (unit scale) |
| `gate_ema` | unallocated; first token of each row sets $G = G^*$ (first_gate) |
| `gate_ready` | False |
| $\omega_i$ | log-spaced over $[\omega_{lo}, \omega_{hi}]/\Delta t_{\text{token}}$ from `omega_token_init`, all distinct; $a_i = \operatorname{logit}\!\big((\omega_i - \omega_{\min})/(\omega_{\max}-\omega_{\min})\big)$ |
| $\zeta_i$ | uniform on `zeta_init`; $d_i = \operatorname{softplus}^{-1}(\zeta_i - \zeta_{\min})$ |
| $\sigma_r$ | `sigma`; $s_\sigma = \operatorname{softplus}^{-1}(\sigma - \sigma_{\min})$ |
| erase bias $b_\epsilon$ | $-3$ ($\sigma(-3) \approx 0.047$: memory retains ~95 % per token at init) |
| other linear layers, embedding, LayerNorm | PyTorch defaults |
| seeds | Python, NumPy, PyTorch (CPU and CUDA) from the configured seed |

Initial frequency coverage is verified by tests and reported.

## 16. Project structure

```text
<repo>/
├── ChordNet_v0.3.1_Sound_Vibration_Research_Specification.md   # this contract
├── pyproject.toml
├── README.md
├── configs/        small.yaml (medium, large, xlarge, research_max, experimental: later phases)
├── src/chordnet/
│   ├── __init__.py
│   ├── config.py        # dataclasses, validation, YAML loading
│   ├── model.py
│   ├── oscillator.py
│   ├── resonance.py     # resonance kinds + build_resonance
│   ├── coupling.py
│   ├── chord.py
│   ├── memory.py
│   ├── decoder.py
│   ├── state.py
│   ├── training.py
│   ├── data.py
│   └── metrics.py
├── tests/
│   ├── test_oscillator.py
│   ├── test_resonance.py            # harmonic_baseline specifics
│   ├── test_resonance_contract.py   # §4.3.1, every kind
│   ├── test_coupling.py
│   ├── test_chord.py
│   ├── test_memory.py
│   ├── test_state.py
│   ├── test_model.py
│   └── test_checkpoint.py           # with checkpoint.py (Phase 4)
├── experiments/    delayed_recall.py (Phase 2); associative_recall.py, language_model.py,
│                   benchmark_scaling.py, run_ablations.py (later phases)
├── scripts/        train.py, evaluate.py, profile.py (later phases)
├── docs/           evidence, changelog, archive (non-normative)
└── outputs/        one new directory per run, never overwritten
```

`checkpoint.py`, `baselines.py` and generation are added in the phases that need
them. The structure follows real needs.

## 17. Testing requirements

### 17.1 Unit tests

Frequency cap and positivity (also under adversarial optimization); damping
positivity; resonance contract (§4.3.1) for every implemented kind and loud failure
for unimplemented kinds; symmetric nonnegative coupling with zero diagonal;
single-equation EMA with bounded step and first_gate per row; coupling change bound;
Laplacian PSD; integration accuracy and finiteness; energy cases 1-3; stability
checks (construction, exact spectrum, damped spectral radius versus scalar theory);
chord indexing `i < j` only, feature values, shapes and gradients; memory bounded and
differentiable, read before write, each ablation path; row-selective reset,
detachment, dtype policy.

### 17.2 Checkpoint tests

`test_checkpoint.py` (Phase 4): model and optimizer state save/load; recurrent state
save/load; configuration and seed metadata; resumed training gives finite loss;
clear compatibility errors.

### 17.3 Integration tests

One training step on CPU; one on CUDA when available (BF16); chunked forward equals
unchunked; reset between unrelated documents; small associative-recall batch end to
end (Phase 3); benchmark output includes hardware and memory fields (Phase 5).

## 18. Logging and reproducibility

Every run saves: resolved configuration; git commit hash if available; dependency
versions; hardware metadata; seeds; training and validation metrics; throughput and
peak VRAM; parameter count; failure details including OOM; checkpoint paths.
Structured JSONL metrics; raw logs and summaries kept separate; never overwrite a
previous experiment directory.

## 19. Deliverables

1. runnable PyTorch model; 2. documented configuration files; 3. unit and integration
tests; 4. associative-recall experiment; 5. language-modeling experiment; 6. GRU and
Transformer baselines; 7. scaling benchmark; 8. profiling and reproducibility
metadata; 9. README; 10. experiment report separating measured results from hypotheses.

## 20. Implementation instructions

Implement incrementally, one phase at a time. Do not proceed to the next phase until
the current phase's tests pass and its numerical assumptions are documented here.
Do not invent benchmark values, claim tests passed without running them, or change
equations silently. A necessary implementation decision is first written into this
specification, then implemented.

## Appendix A. Known limitations of v0.3.1 (measured or derived)

1. **Damping can break the frequency cap's margin.** At $\omega h = 1.6$ the damped
   Euler-Cromer mode is unstable for $\zeta > 0.225$ (§4.7 item 3). $\zeta$ is
   unbounded. The runtime check detects this; no parameterization prevents it yet.
   Open decision: cap $\zeta$, derive $\omega_{\max}$ jointly with $\zeta_{\max}$, or
   rely on runtime checks.
2. **Baseline resonance maximum is below 1** ($\approx 0.58$ with defaults, §4.3.3).
3. **Frozen-matrix stability** does not guarantee stability under time-varying $K_t$;
   only the change bound and monitoring are provided (§4.7 item 4).
4. **Normalization warm-up:** from `x_ema = 1`, a 1e-3 amplitude needs about 1400
   tokens to be normalized with $\mu = 0.99$.
5. **Dense `gate_ema`** is $O(BN^2)$ (§9.1).
6. **TBPTT** retains all chunk graphs until backward (§8).
