# ChordNet — Intelligence Through Vibration

## Unified Research Document: Philosophy, Strategy, Specification and Implementation Contract

**Version:** 0.3.1 (unified)\
**Date:** 2026-12-12\
**Status:** Normative. This is the only governing document of the project.

------------------------------------------------------------------------

## How this document is organized

| Part | Content | Role |
|---|---|---|
| **P** | Fundamental Research Philosophy | enduring research direction and design principles |
| **C** | Challenge the Conventional LLM Paradigm | research ambition, experimental ladder, research discipline |
| **S** | Specification and Implementation Contract (§1–§20, Appendix A) | **binding** mathematical and engineering contract |
| **B** | Conflict register | recorded conflicts between P/C and S, with status |
| **D** | Owner decisions on direction | strategic decisions that order the work |
| **H** | Document history | sources and supersession |

### Precedence rules

1. **Part S is the single source of truth for implementation.** Code (`src/chordnet`),
   configuration (`configs/*.yaml`) and tests (`tests/`) implement exactly Part S.
   An equation, state, default or invariant changes first in Part S, then in code,
   configuration and tests in the same commit.
2. **Parts P and C govern direction, not equations.** They decide what is worth
   investigating and how evidence is judged. They never silently change Part S.
3. **Conflicts are recorded, not resolved silently.** When P or C conflicts with S,
   the conflict is entered in Part B with a proposed resolution and decided
   explicitly by the project owner (P §7).
4. **New mechanisms** suggested by P or C enter Part S as named experimental variants
   with a mathematical definition, a configuration switch, tests, an ablation and a
   documented compute and memory cost (P §7, S §4.10).
5. Everything else in `docs/` (changelog, phase evidence, archive) is non-normative.

### Section references

- `P§n`, `C§n`: sections of Parts P and C (headings carry the prefix).
- `§n` without prefix: Part S (stable numbering, used in code and tests).

------------------------------------------------------------------------

# Part P. Fundamental Research Philosophy (v1.0)

*Governing research direction. Source: `docs/archive/ChordNet_Fundamental_Research_Philosophy_v1.0.md`.*


## P1. Core premise

ChordNet explores a different computational paradigm for artificial intelligence: information processing through dynamic vibrational systems.

The physical world contains many forms of oscillation, vibration, waves, fields, resonance, synchronization, interference, and coupled dynamics. These phenomena provide a rich conceptual and mathematical foundation for investigating new ways to represent, transform, retain, and retrieve information.

ChordNet asks:

> Can useful forms of computation and learning emerge from systems whose internal information is represented and processed through interacting vibrational states?

This is a research hypothesis, not an established scientific conclusion. Its value must be demonstrated through mathematical analysis and controlled experiments.

## P2. What ChordNet is — and is not

ChordNet is a **sound- and vibration-inspired computational architecture**.

It is not:
- a digital guitar;
- a simulation of a conventional musical instrument;
- a model constrained by human hearing;
- an implementation of Western music theory;
- a neural network that merely adds oscillators as decoration;
- a claim that every physical phenomenon is literally the same kind of vibration.

Musical terms such as *string*, *chord*, and *harmony* are intuitive names for computational concepts. They do not impose musical constraints.

The architecture must be free to discover useful relationships that have no direct equivalent in musical intervals, acoustic instruments, or human auditory perception.

## P3. Foundational concepts

### P3.1 Vibration and dynamic state

Information may be represented by a system's evolving state rather than only by static scalar activations.

A basic oscillator state can include displacement and velocity:

\[
S_i(t)=\{x_i(t),v_i(t)\}
\]

Future variants may use richer state representations, including phase, envelopes, frequency trajectories, and additional latent dynamic variables.

### P3.2 Frequency

Frequency describes the temporal behavior of an oscillatory process.

ChordNet must not assume that each computational element has only one immutable frequency. Fixed natural frequencies are a useful baseline; learned, adaptive, context-dependent, and time-varying frequency behavior are valid research directions.

### P3.3 Amplitude

Amplitude describes the magnitude or intensity of an oscillatory state. Its role in information representation must be investigated independently from frequency and phase.

Normalization must prevent low-frequency or high-amplitude components from dominating merely because of parameterization or numerical scale.

### P3.4 Phase

Phase describes the relative position of oscillatory processes in their cycles. Phase relationships may carry information that cannot be represented by frequency or amplitude alone.

Phase estimation must handle near-zero amplitude carefully, because phase becomes ill-conditioned when the oscillatory magnitude approaches zero.

### P3.5 Resonance

Resonance describes enhanced interaction or response under particular relationships between dynamic processes.

ChordNet must not restrict resonance to conventional musical intervals or a fixed list of integer ratios. Such ratios may be used as one experimental baseline, but the architecture should support:
- continuous frequency-compatibility functions;
- non-harmonic relationships;
- multiple resonance bands;
- context-dependent resonance;
- learned resonance kernels;
- phase-sensitive resonance.

### P3.6 Interference and modulation

Interactions may produce constructive or destructive effects, beats, envelopes, modulation, synchronization, phase drift, and other emergent patterns.

These mechanisms should be investigated as computational operations, not assumed to be useful merely because they occur in acoustics.

### P3.7 Coupling and interaction

The behavior of one oscillator may depend on the states of other oscillators.

Coupling may be symmetric or explicitly directed; static or dynamic; local, sparse, low-rank, or dense; linear or nonlinear; dependent on input, context, state, frequency, or phase.

Each coupling family must have a precise mathematical definition and tests for its intended properties.

### P3.8 Memory

Memory should represent information from prior interactions in a form that can influence future processing.

The research direction includes selective writing, erasing, retrieval, persistence, reactivation, and potentially distributed memory encoded in stable or recurring dynamic patterns.

A memory mechanism is not complete unless the architecture defines what is written, when and how it is written, what can be erased or overwritten, how memory is read, how retrieved information affects computation, and how memory behaves across sequence and document boundaries.

### P3.9 Emergence and self-organization

ChordNet should allow useful collective patterns to emerge from interactions among simpler dynamic components.

The architecture must not hard-code the answer to what a useful vibrational pattern looks like. Learning should be able to discover useful frequency relationships, synchronization, resonance structures, and interaction patterns.

Emergence must be evaluated through measurable behavior and controlled ablations, not asserted from visualizations alone.

## P4. The computational hypothesis

> A sufficiently expressive and trainable system of interacting vibrational states may learn useful representations and computational behaviors through the dynamics of frequency, amplitude, phase, resonance, interference, coupling, and memory.

This hypothesis leads to testable questions:

1. Can vibrational state trajectories encode useful information more effectively than static activations in selected tasks?
2. Do phase relationships add measurable value beyond amplitude and frequency?
3. Can learned resonance relationships improve information routing or representation?
4. Can dynamic coupling discover useful relationships that fixed connectivity cannot?
5. Can persistent, selective memory emerge from recurring or stabilized dynamic patterns?
6. Can the system perform associative recall and sequence modeling competitively under controlled parameter, compute, and time budgets?
7. Which components provide measurable benefits, and which add complexity without benefit?

Negative results are valid and valuable. The project must preserve them.

## P5. Design principles

### Principle 1 — No musical constraints

Do not constrain oscillator counts, frequencies, ratios, phases, or interactions to what a human can play, hear, or recognize.

### Principle 2 — Discover, do not prescribe

Prefer mechanisms that allow learning to discover useful patterns over manually defining those patterns in advance.

### Principle 3 — Physics-inspired, not physics-claimed

Use established mathematical tools from oscillators, waves, dynamical systems, and signal processing where appropriate. Clearly distinguish physically established equations, mathematical abstractions, engineering approximations, and speculative architectural hypotheses.

Do not claim that a computational analogy is a literal physical model unless its assumptions justify that claim.

### Principle 4 — Mathematical contracts before implementation

Every mechanism must specify state variables, update equations, parameter domains, numerical integration method, stability assumptions, boundary and reset behavior, computational and memory complexity, and tests that verify the contract.

### Principle 5 — Numerical stability is mandatory

Creative architectural freedom does not remove numerical constraints. Frequency bounds, coupling strength, integration step size, state normalization, and precision must be designed and tested together.

### Principle 6 — Scalability is part of the architecture

Dense pairwise interactions may be useful for small experiments but can become prohibitively expensive. The design should support structured, sparse, low-rank, blockwise, or approximate mechanisms without changing the research question silently.

### Principle 7 — Baselines and ablations are mandatory

Compare against appropriate GRU and Transformer baselines. Use parameter-matched and compute/time-aware comparisons. Ablate frequency, phase, resonance, coupling, chord features, and memory independently.

### Principle 8 — Evidence over narrative

Do not claim that ChordNet learns, reasons, remembers, or performs better unless the relevant behavior has been measured. Record configurations, seeds, hardware, software versions, failures, and results.

## P6. Research roadmap

The foundational philosophy guides the long-term research program, but it does not override the staged implementation plan.

### Stage A — Validate the dynamical substrate

Validate oscillator equations, integration, frequency bounds, damping, coupling, resonance, phase calculations, normalization, and stability.

### Stage B — Validate information flow

Demonstrate that input signals can reliably excite the system, that state changes are differentiable, and that useful information can be decoded from the resulting dynamics.

### Stage C — Validate memory

Test selective write, erase, read, persistence, reset, and associative recall.

### Stage D — Validate learning

Train on controlled synthetic tasks and compare with GRU and Transformer baselines.

### Stage E — Explore richer vibrational dynamics

Introduce separately switchable experiments for context-dependent frequency, phase-sensitive coupling, continuous and learned resonance kernels, multiple resonance bands, beat and envelope features, nonlinear and higher-order interactions, and self-organizing dynamic structures.

### Stage F — Scale and evaluate

Measure quality, parameter count, FLOPs where available, wall-clock time, throughput, peak VRAM, and scaling behavior.

Do not introduce all advanced mechanisms simultaneously. Each extension must be independently testable and comparable to the validated baseline.

## P7. Relationship to the ChordNet implementation specification

This document defines the enduring research philosophy. It does not replace the versioned mathematical and implementation specification.

The implementation specification remains responsible for exact equations, configuration keys, tensor shapes, initialization, numerical constraints, state lifecycle, tests, and experiment protocols.

When a proposed implementation conflicts with this philosophy, record the conflict and evaluate it explicitly. Do not silently change the implementation contract.

When the philosophy suggests a new mechanism, introduce it as a named experimental variant with a mathematical definition, a configuration switch, tests, an ablation, and a documented compute and memory cost.

The initial fixed-frequency, harmonic-baseline implementation is a controlled starting point, not the final definition of ChordNet.

## P8. Project statement

**ChordNet — Intelligence Through Vibration**

ChordNet investigates artificial intelligence through the computational principles of vibration, frequency, amplitude, phase, resonance, interference, coupling, memory, and emergent dynamic patterns.

It is not designed to imitate music. It is designed to investigate whether interacting vibrational systems can become a useful foundation for learning and information processing.

**The system should discover its own useful patterns. We define the dynamics, provide the learning process, and let experiments determine what works.**

## P9. Short principle for project README

> ChordNet is a sound- and vibration-inspired AI research architecture. It explores information processing through interacting oscillatory states, frequency, amplitude, phase, resonance, interference, dynamic coupling, and emergent patterns. Musical terminology is metaphorical, not restrictive. The goal is to discover whether learned vibrational dynamics can support useful computation, representation, and memory. All architectural claims are hypotheses to be validated through reproducible experiments.

---

# Part C. Challenge the Conventional LLM Paradigm (v1.0)

*Strategic research direction. Source: `docs/archive/ChordNet_Challenge_the_Conventional_LLM_Paradigm_v1.0.md`.*


## C1. The ambition

ChordNet aims to challenge the dominant computational paradigm used by modern large language models (LLMs).

The goal is not merely to build a Transformer variant with oscillator-inspired components. The goal is to investigate whether a fundamentally different computational substrate—based on vibration, frequency, amplitude, phase, resonance, interference, dynamic coupling, and persistent state—can learn useful representations, memory, prediction, and eventually language.

The project should be ambitious in its research questions and strict in its evidence.

**We are not trying to make a slightly different LLM. We are testing whether language intelligence can emerge from a different computational architecture.**

This is a research ambition, not a claim that ChordNet currently matches or surpasses existing LLMs.

## C2. What exactly are we challenging?

Modern LLMs are not all identical, but a common architecture uses:
- tokenization and token embeddings;
- stacked neural network blocks;
- attention or related sequence-mixing mechanisms;
- learned projections and nonlinear transformations;
- positional or sequence information;
- autoregressive next-token prediction;
- trained parameters and runtime caches/state.

ChordNet should investigate alternative mechanisms for the underlying computational functions.

| Common LLM function | ChordNet research hypothesis |
|---|---|
| Token representation | Excitation of a distributed vibrational state |
| Sequence mixing / attention | Resonance, interference, and dynamic coupling |
| Positional information | Temporal evolution, phase, and state history |
| Intermediate representations | Collective oscillator and chord states |
| Runtime context | Persistent, selectively updated dynamic memory |
| Information routing | Learned resonance and context-dependent coupling |
| Sequence prediction | Readout from the evolving vibrational system |

This table is a research map, not a claim that the mechanisms are already equivalent in capability.

## C3. Core research questions

The project should answer these questions experimentally:

1. Can a vibrational dynamical system learn useful representations from sequences?
2. Can resonance and coupling perform useful information-mixing functions without conventional self-attention?
3. Can phase carry useful information beyond amplitude and frequency?
4. Can a system learn its own resonance relationships rather than relying on predefined harmonic ratios?
5. Can persistent vibrational state support long-context memory and associative recall?
6. Can dynamic frequency and coupling adapt to context without destabilizing the system?
7. Can ChordNet learn language structure from raw token sequences?
8. Can it generate coherent text autoregressively?
9. How does its quality scale with data, parameters, compute, context length, and training time?
10. Which tasks reveal genuine strengths or weaknesses relative to GRU and Transformer baselines?

## C4. Do not copy the Transformer inside the oscillator model

A critical project rule:

Do not quietly reintroduce conventional attention, Transformer blocks, or a large conventional sequence model as the actual computational engine while keeping oscillators as a decorative front end.

Hybrid models are allowed as explicit research baselines or later experiments, but they must be labeled honestly:
- pure ChordNet;
- ChordNet with conventional readout;
- Transformer baseline;
- hybrid Transformer–ChordNet.

The pure architecture must be evaluated independently.

## C5. Experimental ladder

### Experiment 1 — Dynamical information processing

**Question:** Can input sequences be encoded in oscillator dynamics and decoded reliably?

Tasks:
- signal reconstruction;
- delayed signal prediction;
- sequence classification;
- temporal pattern discrimination.

Ablations:
- amplitude only;
- frequency only;
- phase only;
- amplitude + frequency;
- amplitude + frequency + phase;
- fixed versus dynamic coupling.

### Experiment 2 — Associative memory

**Question:** Can vibrational state retain and retrieve information?

Tasks:
- key-value associative recall;
- delayed recall;
- increasing number of stored pairs;
- distractor interference;
- variable query delay.

Metrics:
- exact-match accuracy;
- retrieval accuracy by memory load;
- error versus delay;
- memory-state saturation;
- latency and compute.

### Experiment 3 — Sequence modeling

**Question:** Can ChordNet learn statistical structure in token sequences?

Start with small character-level corpora and synthetic grammars. Evaluate:
- next-token cross-entropy;
- perplexity where tokenizer-compatible;
- sequence length generalization;
- sample coherence using both quantitative and carefully documented qualitative evaluation.

Tiny Shakespeare is suitable as a smoke test, not as evidence of general language competence.

### Experiment 4 — Pure ChordNet language model

**Question:** Can the vibrational architecture perform autoregressive language modeling without Transformer attention?

Requirements:
- explicit token-to-excitation mapping;
- defined oscillator state update;
- defined coupling and resonance;
- defined memory read/write;
- defined decoder;
- autoregressive generation loop;
- reproducible training and evaluation.

Report parameter count, training tokens, compute, wall-clock time, throughput, peak VRAM, and quality.

### Experiment 5 — Scaling and comparison

Compare pure ChordNet with GRU and small causal Transformer baselines.

Use:
1. parameter-matched comparisons;
2. compute-aware comparisons;
3. wall-clock comparisons;
4. identical data and evaluation splits;
5. multiple random seeds for final claims.

Track performance against:
- training data size;
- number of oscillators;
- hidden/readout dimension;
- sequence length;
- memory capacity;
- training compute.

Do not infer superiority from a single small task or one metric.

## C6. What would count as a meaningful breakthrough?

A meaningful result does not require beating a frontier LLM immediately.

Evidence of progress could include:
- learning a nontrivial sequence task without attention;
- robust associative recall from persistent dynamic state;
- useful phase-sensitive computation demonstrated by ablation;
- learned resonance relationships that outperform fixed resonance on a controlled task;
- better long-delay recall at comparable parameter or compute budgets;
- competitive small-scale language modeling with a distinct computational mechanism;
- a favorable scaling or energy profile supported by measurements.

A negative result is also useful if it identifies a clear limitation.

## C7. Research discipline

The following rules are mandatory:

- Do not claim that ChordNet is better than Transformers without direct evidence.
- Do not claim that a component is responsible for a result without ablation.
- Do not compare perplexity across incompatible tokenizers or datasets.
- Report parameter count and compute, not just model size.
- Record failed runs and numerical instability.
- Keep the pure ChordNet result separate from hybrid results.
- Preserve the exact configuration, seed, code revision, and hardware for every reported experiment.
- Do not scale before the small model has passed mathematical and learning tests.

## C8. Immediate next steps

The current implementation work should continue in sequence:

1. Complete Phase 1 mathematical and numerical validation.
2. Complete Phase 2 minimal learning experiments.
3. Implement and evaluate associative recall.
4. Establish GRU and small Transformer baselines.
5. Test sequence modeling with a small corpus.
6. Only then begin a pure ChordNet language-model experiment.

The strategic ambition does not justify skipping validation. A failed mathematical foundation would invalidate later language-model results.

## C9. Project declaration

**ChordNet is an attempt to challenge the conventional LLM paradigm by investigating intelligence through vibration.**

We will test whether information can be represented, mixed, remembered, and transformed through interacting vibrational states rather than relying on the standard Transformer computational recipe.

We do not assume that this approach will win. We intend to find out.

**Build a different computational system. Measure what it can do. Let the evidence decide.**

## C10. Precision of claims in architectural comparisons

*Owner addendum, 2026-12-12. Binding for this document and public descriptions.*

**Matrix operations.** ChordNet does not avoid matrix multiplication: embedding,
projections, gates, the Gram matrix, coupling, chord projection, memory and decoder
all use matrix operations. The difference from a Transformer is how information is
mixed and how context is carried through the system state, not the absence of
matrix computation.

**Memory complexity.** With a fixed state dimension, ChordNet's state memory is O(1)
in the processed sequence length T. Total memory is not O(1): it depends on N, batch
size, the autograd graph, checkpointing and the coupling implementation. Dense
coupling can need O(N²) memory or compute; state this cost separately from any
constant-state claim.

**Compute and parallelism.** Full self-attention typically costs O(T²) in sequence
length, with a KV cache that grows with T during autoregressive inference. ChordNet's
state transport can be linear in T when the per-token cost is bounded, but dynamic
coupling and multi-substep integration are expensive, and a gate computed from the
previous state cannot automatically be treated as a parallel scan. Do not claim better
complexity without measuring total cost, including N, substeps, coupling density and
sequence length.

**Temporal structure.** Do not describe a Transformer as having no temporal
structure: positional encodings, the causal mask and token order give it position
and order. The precise difference: ChordNet tries to carry part of the temporal
information in the evolution of a dynamical state (phase, velocity, damping, coupling)
instead of relying only on explicit positional representations and attention over
previous tokens.

**Physical interpretability.** ChordNet offers dynamical-systems diagnostics (energy,
spectrum, frequencies, phase relations, damping, integration stability). Do not claim
such diagnostics are meaningless for Transformers; spectral and other analyses apply
to standard networks too. In ChordNet these quantities are built into the model
definition and its dynamics.

**Resonance and novelty.** Frequency- and context-dependent resonant routing, phase
features and their combination with memory are potentially important contributions.
Do not claim that standard models have no equivalent without a systematic literature
review. Limit novelty claims to the precisely defined combination of mechanisms and
support them by comparison with the closest work, including oscillator RNNs (e.g.
coRNN, UnICORNN, LinOSS) and SSM/LRU approaches.

---

# Part S. Specification and Implementation Contract (v0.3.1)

*Binding contract for code, configuration and tests. Section numbers §1-§20 are
referenced from code and tests and must stay stable.*


## 1. Purpose and research stance

### 1.1 Foundational principle

Defined in Part P (P1-P3, P5) and Part C (C1-C4); not repeated here. Consequences for
this contract: musical terms are metaphors; the harmonic-ratio set is one configurable
`resonance.kind` behind a tested interface (§4.3.1), not a definition of resonance;
new interaction mechanisms enter as named variants (§4.10); the pure architecture
is evaluated separately from hybrids (C§4).
Working rules for AI research collaborators (critical review, falsifiable experiments,
one mechanism at a time, labelled evidence levels) are in
`docs/archive/ChordNet_Claude_Research_Brief_Pulse_Chord_CNRM_v0.1.md`; they do not
change this contract.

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
| $c_t \in \mathbb{R}^{d_c}$ | **pair-feature representation** (output of §5, `PairFeatures`); never an input of the gate |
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

## 5. Pair-feature map (code module `pair_features`)

Naming (B13): this section defines the **pair-feature map**, the fixed pairwise
feature construction and projection below. "Chord" without qualification refers to
the research concept of §14 Phase 3.y. Code: module `chordnet.pair_features`, class
`PairFeatures`, config key `pair_features`; checkpoints and configs saved with the old
key `chord` still load (renamed on load).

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

Ablations (`pair_features.features`): `full` (A and P), `amplitude` (A only), `phase`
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

**v0.3.1 concrete task (`AssociativeRecallTask`, `configs/assoc.yaml`).** Token ids:
keys `0..K-1`, values `K..K+V-1`, distractors `K+V..K+V+R-1`, then `SEP`, `QUERY`,
`ANSWER` (vocabulary $K+V+R+3$). A sequence with $P$ pairs and gap $G$ is
`k_1 v_1 SEP ... k_P v_P SEP f_1..f_G QUERY k_q ANSWER` (length $3P+G+3$); keys are
distinct within a sequence, values independent; the queried pair index is uniform;
loss and accuracy at the ANSWER position only (target $v_q$), chance $1/V$.
Held-out combinations: pairs with $(k + v) \bmod h = 0$ ($h$ = `holdout_mod`) never
occur in training sequences; evaluation reports in-distribution accuracy and held-out
accuracy (queried pair forced to a held-out combination, other pairs as in training).
Training samples $P$ and $G$ uniformly per batch from `train_pairs` and `train_gap`;
evaluation covers `eval_pairs` x `eval_gaps`, including $P$ above the trained maximum
(capacity extrapolation). Number of pairs and number of distractor tokens are separate
factors. All models (ChordNet variants and Phase 3.x baselines) see identical sequences.

### 12.2 Metrics

Exact-match accuracy of the retrieved value; token-level cross-entropy; accuracy by
number of stored pairs; accuracy by query position and sequence length.

### 12.3 Baselines

GRU; small causal Transformer appropriate to the format; oscillator SSM/LRU
(Phase 3.x). Identical examples, splits,
tokenization and budgets. Report parameter count, estimated FLOPs, wall-clock
training and inference time, and peak VRAM.

### 12.4 Experiment B2: temporal XOR with distractors (`TemporalXorTask`, `configs/xor.yaml`)

Second task for the Phase 3.z comparison (2026-12-16). Two bits arrive at different times,
distractors lie before, between and after them, and the answer is their XOR. A single bit
carries no information about the answer, so the model must hold the first bit through the
second gap and combine it with the second; there is no key to look up.

Token ids: bits `0, 1`, distractors `2..R+1`, then `QUERY`, `ANSWER` (vocabulary $R+4$; $R$ = 8
gives 12). A sequence with segment gaps $(g_1, g_2, g_3)$ is
`f_1..f_{g1} a f_1..f_{g2} b f_1..f_{g3} QUERY ANSWER` (length $g_1 + g_2 + g_3 + 4$); $a$, $b$
independent uniform bits; distractors uniform; loss and accuracy at the ANSWER position only,
target token $a \oplus b$ (token id 0 or 1), chance 0.5. Training samples each of $g_1, g_2, g_3$
uniformly from `train_gap` per batch. Evaluation uses $g_1 = g_2 = g_3 = g$ for each `eval_gaps`
value, including $g$ above the trained maximum (length extrapolation, the analogue of the
extrapolation cells of §12.1). There is no held-out combination split: with two bits all four
combinations occur in training. All models see identical sequences (same generators and seeds).

## 13. Baselines and fairness

At minimum: GRU, small causal Transformer, and an oscillator SSM/LRU baseline
(Phase 3.x), the architecturally closest relative. Two protocols: (1) parameter-matched;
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
- synthetic task **marked delayed recall with interference**:
  sequence `[MARK, key, f_1, ..., f_D, QUERY]`, target `key` at the QUERY position.
  Token ids: keys `0..S-1`, distractors `S..S+R-1`, `QUERY = S+R`, `MARK = S+R+1`
  (vocabulary $S+R+2$). The filler $f_1..f_D$ consists of distractors, except
  `num_interfering` positions (uniform, without replacement) that hold unmarked keys
  drawn uniformly from `0..S-1`. The model must return the marked key, not the most
  recent key. Loss and accuracy at the QUERY position only; chance accuracy $1/S$.
- **Train/evaluate split by delay.** Training samples one delay per batch uniformly
  from `train_delay` = $[D_{\min}, D_{\max}]$ with the whole sequence in one TBPTT
  chunk (`chunk_len` $\ge D_{\max}+3$), so the gradient reaches the key. Evaluation
  runs at each `eval_delays` value, including delays longer than $D_{\max}$, without
  gradients. Accuracy beyond $D_{\max}$ measures retention that was not directly trained.
- verify gradients through oscillator, resonance, coupling, chord, memory, decoder;
- compare `memory.mode = full` and `disabled` for `num_interfering` $\in \{0, 4\}$,
  reporting accuracy per evaluation delay.
- Acceptance: the code path is tested; the comparison is executed and reported
  whatever its outcome (negative results are preserved, P§4).
- History: the first Phase 2 run (unmarked task, delays 5/20/50, no interference)
  reached accuracy 1.000 with and without memory (Part B, B3).
- **Phase 2b result (one seed, seed 0, 512 sequences per delay;
  `outputs/phase2_marked_recall_20261212-220045`).** Accuracy at delays
  20 / 100 / 200* / 500* / 1000* (`*` = longer than any training delay; chance 0.0625):

  | interfering | memory | @20 | @100 | @200* | @500* | @1000* |
  |---|---|---|---|---|---|---|
  | 0 | full | 0.881 | 0.891 | 0.764 | 0.246 | 0.053 |
  | 0 | disabled | 0.586 | 0.352 | 0.213 | 0.098 | 0.049 |
  | 4 | full | 1.000 | 1.000 | 1.000 | 0.359 | 0.088 |
  | 4 | disabled | 0.062 | 0.049 | 0.049 | 0.062 | 0.064 |

  Memory helps, most clearly under interference; retention falls to chance by 1000.
  A single seed does not establish robustness. The final stability check of this run
  used $K = 0$ (no $\kappa L$); it is superseded by the replication below.
- **Phase 2c: replication (required before Phase 2 is closed).**
  - 2x2 factorial (memory `full`/`disabled` x `num_interfering` 0/4), seeds 0-4,
    CPU, FP32; report mean, standard deviation and per-seed values.
  - Interference scaling, memory `full`, `num_interfering` $\in \{0,1,2,4,8,10\}$
    (bounded by $D_{\min}$ = 10), seeds 0-1, CPU, FP32. Runs execute sequentially in one
    process (a parallel CPU+CUDA attempt halved CPU throughput and was stopped for low RAM).
  - Diagnostics at every progress check and at the end, for every evaluation delay:
    frozen-coupling stability (§4.7) over the **actual** $K_t$ of every token (every
    $\lceil T/128 \rceil$-th token at the end), and memory write/erase/read gate means
    and saturation fraction $|m| > 0.95M$ (§6.4). Tracing does not change the computation.
- **Phase 2c result (2026-12-13, CPU FP32, 512 sequences per delay).**
  Factorial, seeds 0-4 (`outputs/phase2_marked_recall_factorial_cpu_20261213-110132`).
  Paired difference full - disabled per seed, mean with 95% t-interval (4 df):

  | interfering | delay | full mean +- SD | disabled mean | paired diff | 95% CI | positive seeds |
  |---|---|---|---|---|---|---|
  | 0 | 100 | 0.928 +- 0.081 | 0.577 | +0.351 | [+0.022, +0.680] | 5/5 |
  | 0 | 200* | 0.721 +- 0.208 | 0.338 | +0.383 | [-0.085, +0.851] | 4/5 |
  | 0 | 500* | 0.223 +- 0.108 | 0.078 | +0.145 | [+0.018, +0.271] | 5/5 |
  | 4 | 100 | 0.858 +- 0.273 | 0.060 | +0.798 | [+0.452, +1.144] | 5/5 |
  | 4 | 200* | 0.805 +- 0.284 | 0.059 | +0.746 | [+0.394, +1.099] | 5/5 |
  | 4 | 500* | 0.263 +- 0.105 | 0.061 | +0.202 | [+0.067, +0.337] | 5/5 |

  With interference, `disabled` is at chance in all 5 seeds; `full` reaches 0.89-1.00 at
  @200 in 4 of 5 seeds (seed 1: 0.30, training did not converge). Without interference
  the oscillator state alone sometimes retains the key (`disabled` seed 1: 0.867 at @100),
  and the @200 paired interval includes 0. @1000 is near chance in all runs.
  Interference scaling, `full`, seeds 0-1 (`outputs/phase2_marked_recall_scaling_cpu_20261213-153708`),
  @200: interfering 0/1/2/4/8/10 gives seed 0: 0.764/0.912/0.996/1.000/0.936/0.998,
  seed 1: 0.654/0.957/0.932/0.303/0.133/0.189. Interference makes optimization seed-dependent.
  All 32 runs: spectral radius with the actual $K_t$ 0.992-0.998; memory saturation 0.
- **Memory-contribution criterion** (fixed after Phase 2c, applies to future replications):
  at @200, mean paired difference full - disabled $\ge +0.10$, positive in $\ge 4/5$ seeds,
  95% interval excluding 0, no material loss at @20/@100; extend to 10 seeds if the
  interval is too wide. Phase 2c meets it with interference 4, not without interference.
- **Phase 2d result (2026-12-13).** Retrained checkpoints reproduce Phase 2c exactly
  (`outputs/phase2_marked_recall_phase2d_ckpt_20261213-*`). State ablation at the query
  (`outputs/phase2d_state_ablation_20261213-232100`), `full`, mean +- SD over seeds 0-4:

  | interfering | delay | none | sham | reset_m | reset_xv | reset_osc_clean | reset_all |
  |---|---|---|---|---|---|---|---|
  | 0 | 100 | 0.928 +- 0.081 | 0.928 | 0.077 +- 0.037 | 0.776 +- 0.337 | 0.812 +- 0.240 | 0.073 |
  | 0 | 200 | 0.721 +- 0.208 | 0.721 | 0.063 +- 0.029 | 0.696 +- 0.335 | 0.727 +- 0.212 | 0.059 |
  | 4 | 100 | 0.858 +- 0.273 | 0.858 | 0.062 +- 0.009 | 0.861 +- 0.272 | 0.861 +- 0.270 | 0.065 |
  | 4 | 200 | 0.805 +- 0.284 | 0.805 | 0.059 +- 0.007 | 0.816 +- 0.288 | 0.815 +- 0.286 | 0.058 |

  Findings: `sham` equals `none` in every run (the intervention path is neutral).
  In trained `full` models the key is held in $m$: `reset_m` gives chance in all 10
  models. Resetting $x, v$ leaves accuracy unchanged in 9 of 10 models and sometimes
  raises it (seed 1, no interference, @200: 0.65 -> 0.82). Exception: seed 2 without
  interference needs both ($x, v$ reset: 1.00 -> 0.19 at @100). So the oscillator
  retention seen in `disabled` models (Phase 2c) is not used once $m$ exists.
  RMS of $x, v, m$ and the read gate do not separate correct from wrong answers
  (e.g. interference 4, seed 1, @200: $m$ RMS 1.19 vs 1.17, read gate 0.52 vs 0.52);
  max $|m|$ before the query is about 1.54 = 0.77 M. Failures are therefore not
  explained by lost magnitude or saturation; what $m$ encodes needs a content probe.
  Scope of the reset test: the state is reset before QUERY is processed, so the
  oscillators still respond to QUERY itself. The test shows that the *carried*
  oscillator state is not needed at the query; it does not show that the oscillators are
  unused, e.g. while the key is written into $m$.
- **Phase 2 closed (2026-12-13).** Exit evidence: replicated paired memory effect under
  interference (Phase 2c) and a causal state ablation locating the key in $m$ (Phase 2d).
  Linear probes (`experiments/linear_probe.py`) run as a diagnostic, not as an exit
  condition. Open for later phases: retention at 1000, non-converging seeds.
- **Phase 2d: state-ablation controls (method).** Retrain `full` x `num_interfering`
  0/4 x seeds 0-4 with saved weights (`--save-checkpoints`). On each checkpoint, without
  training, run the evaluation sequences up to the QUERY token, intervene on the state,
  then process QUERY (`experiments/state_ablation.py`): `none`; `sham` (cloned state);
  `reset_m`; `reset_xv` ($x = v = 0$, normalizer and gate state kept);
  `reset_osc_clean` ($x = v = 0$, EMAs reset, `gate_ready` false, $m$ kept);
  `reset_all` (§10 document reset). Per example: RMS of $x, v, m$ after the key and before
  the query, max $|m|$, read gate at the query, split by success under `none`.
  Non-converging seeds: inspect loss and gradient curves before changing steps,
  learning rate or curriculum; a curriculum is a separate, versioned training protocol.

### Phase 3 -- Associative recall

Experiment B; GRU and Transformer baselines; accuracy by memory load and sequence
length; memory gate and saturation inspection; runtime stability diagnostics (§4.7)
logged during training.

#### Phase 3.x -- Oscillator SSM/LRU control group (mandatory, before the language experiment)

Purpose: isolate the contribution of resonance, dynamic coupling, phase features and
memory from the plain oscillatory state-space core (Part B, B12).

1. Implement a minimal oscillator SSM/LRU baseline. Its equations and state are
   written into this Part S before implementation (§20).
2. Same input representation, output decoder, data, splits and training protocol as
   ChordNet.

**Baseline definitions (v0.3.1, `src/chordnet/baselines.py`).** Every baseline replaces
only the core that maps embeddings $e_t$ to the representation $c_t \in \mathbb{R}^{d_c}$;
embedding, selective memory (§6, any `memory.mode`), decoder (§6.3), loss, data,
optimizer, steps, batch size, seeds and evaluation are those of ChordNet.

- **Oscillator SSM (`ossm`)**: $N_s$ uncoupled linear damped oscillators, discretized
  exactly over one token duration $\Delta = S\,dt$ (no integrator stability limit):
  $$s_k = -\zeta_k\omega_k + i\,\omega_k\sqrt{1-\zeta_k^2},\quad \lambda_k = e^{s_k\Delta},\quad
  h_t = \lambda \odot h_{t-1} + \gamma \odot (B e_t),\quad \gamma_k = \sqrt{1-|\lambda_k|^2}$$
  $h_t \in \mathbb{C}^{N_s}$, $B \in \mathbb{C}^{N_s\times d_e}$ (two real matrices).
  $\omega, \zeta$ use the parameterization and initialization of §4 ($\omega$ sigmoid-capped,
  log-spaced in `omega_token_init`; $\zeta = \zeta_{\min} + \mathrm{softplus}$, clamped to
  $\le 0.999$ for the underdamped form). Readout $c_t = W_c[\mathrm{Re}\,h_t;\ \mathrm{Im}\,h_t] + b_c$.
  This is the diagonal (S4D/LRU-type) oscillatory state-space core: no coupling, no
  resonance, no nonlinearity in the state, no pair features. State: $h$ (complex, FP32).
- **GRU (`gru`)**: one GRU layer with hidden size $H$; $c_t = W_c h_t + b_c$.
- **Causal Transformer (`transformer`)**: $L$ pre-norm layers, model width $d_e$, 4 heads,
  feed-forward width $2d_e$, causal mask, fixed sinusoidal positions (so evaluation beyond
  the trained length is defined); $c_t = W_c\,\mathrm{LN}(z_t) + b_c$. Run with
  `memory.mode: disabled` only; it attends over the whole sequence and has no carried state.
- **ChordNet without resonance and dynamic coupling**: `oscillator.kappa = 0`. Resonance
  enters only through $K_t$ (§4.4), so $\kappa = 0$ removes both.
- **Memory variants**: `ossm` and `gru` run with `memory.mode` `disabled` (the plain
  baseline, primary reference) and `full` (same selective memory as ChordNet, so the
  comparison isolates the core). The Transformer runs `disabled` only.
- **Parameter matching**: $N_s$, $H$, $L$ are chosen so that the total parameter count
  (with the same memory and decoder) is within $\pm 10\%$ of full ChordNet; the chosen
  sizes and counts are logged. Compute-aware comparison reports training tok/s and
  wall-clock time of each run on the same device (CPU, FP32).
3. Match parameter count within an agreed range; report **both** parameter-matched
   and compute-matched results.
4. Compare on: Phase 2b marked recall; sequence-modeling tasks; the small language corpus.
5. Ablations (one at a time): no resonance factor ($R$ = const); no dynamic
   gate/coupling; no phase features (`pair_features.features: amplitude`); no selective
   memory (`memory.mode: disabled`); full ChordNet.
6. Save configurations, seeds, checkpoints, logs and results for reproduction.

Required comparison set:

| Model | Isolates |
|---|---|
| Oscillator SSM / LRU | oscillatory dynamics and state transport without resonant routing |
| ChordNet without resonance and dynamic coupling | remaining ChordNet components without the key routing mechanism |
| Full ChordNet | resonance, dynamic coupling, phase features, selective memory |
| GRU | classical recurrent reference |
| Small causal Transformer | attention reference |

Metrics for every model: parameter count; training FLOPs where reliably estimable;
training and inference time; tokens per second; peak VRAM; task quality (loss,
accuracy, task metrics); sequence length and query position; scaling with sequence
length. Additionally for ChordNet: integration stability; frequency spectrum and
distribution; energy and damping; resonance-gate and coupling statistics; contribution
of phase features; memory read/write/erase gate behaviour.

**Phase 3.x result, marked recall (2026-12-14, CPU FP32, seeds 0-4, 1500 steps).**
Table: `outputs/phase3x_comparison.md` (`experiments/compare_phase3x.py`). Mean accuracy;
converged = accuracy $\ge 0.9$ at @100.

| model | memory | interf. | params | @100 | @200* | @500* | @1000* | converged | train tok/s |
|---|---|---|---|---|---|---|---|---|---|
| ChordNet | full | 0 | 150979 | 0.928 | 0.721 | 0.223 | 0.073 | 3/5 | 6717 |
| ChordNet $\kappa=0$ | full | 0 | 150979 | 0.833 | 0.714 | 0.195 | 0.082 | 4/5 | 7211 |
| GRU | disabled | 0 | 143706 | 1.000 | 1.000 | 1.000 | 1.000 | 5/5 | 93143 |
| GRU | full | 0 | 151898 | 1.000 | 1.000 | 0.984 | 0.978 | 5/5 | 21511 |
| Oscillator SSM | disabled | 0 | 143170 | 0.069 | 0.061 | 0.059 | 0.064 | 0/5 | 97605 |
| Oscillator SSM | full | 0 | 151362 | 0.267 | 0.257 | 0.258 | 0.227 | 1/5 | 32833 |
| Transformer | disabled | 0 | 152866 | 1.000 | 1.000 | 1.000 | 0.995 | 5/5 | 131081 |
| ChordNet | full | 4 | 150979 | 0.858 | 0.805 | 0.263 | 0.095 | 4/5 | 6913 |
| ChordNet $\kappa=0$ | full | 4 | 150979 | 0.880 | 0.873 | 0.288 | 0.072 | 4/5 | 9229 |
| GRU | disabled | 4 | 143706 | 0.449 | 0.450 | 0.445 | 0.455 | 2/5 | 92825 |
| GRU | full | 4 | 151898 | 1.000 | 1.000 | 0.987 | 0.950 | 5/5 | 32836 |
| Oscillator SSM | full | 4 | 151362 | 0.462 | 0.448 | 0.379 | 0.329 | 2/5 | 32606 |
| Transformer | disabled | 4 | 152866 | 1.000 | 1.000 | 1.000 | 0.993 | 5/5 | 131162 |

**Pair-feature ablations (2026-12-14, same protocol, seeds 0-4).** `pair_features.features`
= `none` (pair-feature map removed, 87491 params)
and `amplitude` (A only, no phase term P, 119235 params). Not parameter-matched to full
ChordNet (150979): smaller models, so read as "component removed", not as a matched comparison.

| variant | interf. | @100 | @200* | @500* | @1000* | converged |
|---|---|---|---|---|---|---|
| no pair features | 0 | 0.791 | 0.689 | 0.461 | 0.421 | 3/5 |
| amplitude only | 0 | 0.430 | 0.416 | 0.145 | 0.105 | 1/5 |
| no pair features | 4 | 0.587 | 0.567 | 0.442 | 0.360 | 2/5 |
| amplitude only | 4 | 0.673 | 0.639 | 0.226 | 0.111 | 3/5 |

Observation: removing pair features lowers convergence (seed variance large, SD 0.2-0.4) but
converged no-pair seeds extrapolate better to @500/@1000 than full ChordNet (0.46/0.42 vs
0.22/0.07 at interf. 0). Amplitude-only is worst at interf. 0. With 5 seeds and this variance
no component claim is supported; the phase term P is not shown to be necessary.

**Experiment B result, associative recall (§12.1; 2026-12-14, CPU FP32, seeds 0-2, 3000 steps).**
Per-run tables: `outputs/expB_assoc_*/summary.md`. Mean accuracy over 3 seeds, gap 10;
P16 is above the trained maximum (8 pairs). Held-out = query pair with (k+v) % 5 == 0, never
seen in training.

| model | memory | P2 in | P4 in | P8 in | P16* in | P1 held | P2 held | P4 held |
|---|---|---|---|---|---|---|---|---|
| ChordNet | full | 0.936 | 0.795 | 0.553 | 0.319 | 0.479 | 0.256 | 0.065 |
| ChordNet $\kappa=0$ | full | 0.940 | 0.796 | 0.549 | 0.341 | 0.471 | 0.258 | 0.083 |
| GRU | disabled | 0.926 | 0.749 | 0.492 | 0.249 | 0.518 | 0.169 | 0.031 |
| GRU | full | 0.925 | 0.784 | 0.515 | 0.290 | 0.392 | 0.125 | 0.016 |
| Oscillator SSM | full | 0.926 | 0.732 | 0.458 | 0.272 | 0.770 | 0.357 | 0.080 |
| Transformer | disabled | 0.704 | 0.521 | 0.396 | 0.173 | 0.996 | 0.627 | 0.402 |

Observations. (1) In distribution, all recurrent models sit within a few points of each other;
ChordNet is marginally highest at P4/P8 (+0.01 to +0.06 over GRU), not tested for significance
with 3 seeds. (2) $\kappa=0$ again matches full ChordNet: no evidence that resonance/coupling
contributes. (3) Held-out combinations collapse for every recurrent model (P4 held <= 0.08):
they learn trained key-value combinations, not a general binding. (4) The Transformer is
bimodal: seed 0 reaches P8 0.84 in-dist and 0.59 held-out; seeds 1-2 fail at P >= 2. When it
converges it is the only model that generalises to held-out combinations. B12 still not met.

#### Phase 3.z -- Oscillator transport isolation (owner decision 2026-12-14)

Question: does the oscillator time evolution contribute anything that an ordinary learned
recurrent update in the same pipeline does not? Model kind `chordnet_rnn`: ChordNet with the
oscillator transport (input projection $U$, oscillator bank, resonance $R$, dynamic coupling)
replaced by a GRU cell. Everything else is unchanged: embedding, amplitude EMA normaliser,
pair-feature map, selective memory, decoder, training and data.

Per token: $h_t = \mathrm{GRUCell}(e_t, h_{t-1})$ with $h \in \mathbb{R}^{2N}$;
$x_t = h_{t,1:N}$, $v_t = h_{t,N+1:2N}$; then $\hat x, \hat v$ by the same EMA normaliser,
$c_t = \mathrm{PairFeatures}(\hat x_t, \hat v_t)$, memory and decoder as in §3. State carries
$x, v$ (so $h = [x; v]$), $m$ and the EMAs; gate fields are unused. Parameters (assoc config,
N=32): oscillator transport 26977, GRU cell 24960; total 150699 vs 152716 (-1.3%, within
±10%).

Protocol: Experiment B (§12.1), `configs/assoc.yaml`, memory full, seeds 0-2, compared with
ChordNet full and $\kappa=0$ above. Decision rule: if `chordnet_rnn` matches or beats
ChordNet in-distribution and held-out (no seed-consistent ChordNet advantage), the oscillator
branch stops in its current form; if ChordNet is consistently better, isolate which part of the
oscillator transport carries the gain before any new architecture (CNRM stays gated).

**Phase 3.z result (2026-12-14, CPU FP32, seeds 0-2, 3000 steps).** Run dir
`outputs/expB_assoc_chordnet_rnn_*`. Mean accuracy, gap 10 unless stated.

| model | P2 in | P4 in | P8 in | P16* in | P8 in G50* | P1 held | P2 held | P4 held | train tok/s |
|---|---|---|---|---|---|---|---|---|---|
| ChordNet (oscillator) | 0.936 | 0.795 | 0.553 | 0.319 | 0.507 | 0.479 | 0.256 | 0.065 | ~6k |
| `chordnet_rnn` (GRU transport) | 0.934 | 0.788 | 0.503 | 0.303 | 0.491 | 0.544 | 0.191 | 0.029 | ~25k |

Paired by seed, P8/G10 in-dist: ChordNet higher in 3/3 seeds, differences +0.049/+0.055/+0.045,
mean +0.050, 95% t-interval (2 df) [+0.038, +0.062]. Held-out P4: ChordNet higher in 3/3
(+0.016/+0.088/+0.006). Not consistent elsewhere: P8/G50 differences -0.017/+0.064/+0.002,
held-out P1/P2 mixed. With $\kappa=0$ equal to full ChordNet, any gain comes from the
uncoupled oscillator bank (local damped dynamics, $U$, $\omega^2$ excitation scaling), not from
resonance or coupling. Reading: a small, seed-consistent in-distribution advantage at the
largest trained load (P8, ~5 points) at 4-5x lower throughput; no generalisation advantage.
Under the decision rule this is a "consistently better" result on one cell only; the next step,
if pursued, is isolating which oscillator-bank property carries it (owner decision).

**Phase 3.z replication (pre-registered 2026-12-14, before running).** ChordNet and
`chordnet_rnn`, seeds 0-14 (3-14 new), same protocol. Primary endpoint: paired difference
ChordNet - `chordnet_rnn` in-dist accuracy at P8/G10; 95% paired t-interval (14 df,
t = 2.145). Pass: interval above 0. Secondary (reported, no decision): P8/G50, P4/G10, held-out
P4/G10, throughput. If it passes, next isolation: learned vs fixed (untrained) frequencies.

**Phase 3.z replication result (2026-12-14, seeds 0-14).** Paired difference ChordNet -
`chordnet_rnn`, mean [95% t-interval, 14 df], seeds where ChordNet is higher:

| cell | ChordNet | `chordnet_rnn` | difference | wins |
|---|---|---|---|---|
| **P8/G10 in-dist (primary)** | 0.553 | 0.523 | **+0.031 [+0.015, +0.047]** | 14/15 |
| P2/G10 in-dist | 0.925 | 0.922 | +0.004 [-0.004, +0.011] | 8/15 |
| P4/G10 in-dist | 0.787 | 0.778 | +0.009 [-0.006, +0.024] | 10/15 |
| P8/G50* in-dist | 0.507 | 0.481 | +0.026 [-0.000, +0.052] | 10/15 |
| P16*/G10 in-dist | 0.323 | 0.305 | +0.019 [+0.006, +0.031] | 12/15 |
| P2/G10 held-out | 0.245 | 0.149 | +0.095 [+0.052, +0.138] | 12/15 |
| P4/G10 held-out | 0.061 | 0.021 | +0.041 [+0.025, +0.056] | 15/15 |

Throughput: ChordNet 5.2k, `chordnet_rnn` 27.2k train tok/s. **Primary endpoint passes**:
the uncoupled oscillator bank gives a small, reproducible advantage over a GRU transport in the
same pipeline at high memory load (+3 points at P8; the 3-seed estimate of +5 shrank), and
a larger relative advantage on held-out combinations at P2/P4, though held-out accuracy stays
low in absolute terms (0.25 / 0.06). This is a narrow advantage at 5x compute, not general
superiority; Transformer and GRU baselines are unaffected by it. Next per pre-registration:
learned vs fixed frequencies.

**Phase 3.z fixed-frequency ablation (pre-registered 2026-12-14).** `oscillator.learn_omega`
(default true). False: $\omega$ stays at its log-spaced initialisation (no gradient); damping,
excitation scaling and everything else still train. ChordNet full vs ChordNet fixed-$\omega$,
seeds 0-14, Experiment B, same protocol. Primary endpoint: paired difference at P8/G10 in-dist,
95% t-interval (14 df). Initialisation is identical between arms (same seed; `learn_omega`
only sets `requires_grad`, so the RNG stream and damping init are unchanged). If the interval
contains 0, frequency learning is not shown to contribute (absence of evidence, not
equivalence); next candidate: $\omega^2$ excitation-scaling ablation, all else unchanged. Cost
of the Phase 3.z advantage: ~5.2x lower throughput for +3.1 points at P8/G10.

**Fixed-frequency result (2026-12-14, seeds 0-14; run dirs `outputs/expB_assoc_chordnet_fixomega_*`;
seeds 4 and 12 rerun after a memory-pressure kill, same seeds and protocol).** Paired
differences, 95% t-interval (14 df), wins:

| cell | learned $\omega$ | fixed $\omega$ | `chordnet_rnn` | learned - fixed | fixed - rnn |
|---|---|---|---|---|---|
| **P8/G10 in (primary)** | 0.553 | 0.529 | 0.523 | **+0.024 [+0.012, +0.037]** 13/15 | +0.006 [-0.015, +0.028] 8/15 |
| P4/G10 in | 0.787 | 0.768 | 0.778 | +0.020 [+0.007, +0.033] 11/15 | -0.010 [-0.024, +0.003] 4/15 |
| P16*/G10 in | 0.323 | 0.306 | 0.305 | +0.018 [+0.002, +0.033] 12/15 | +0.001 [-0.015, +0.017] 9/15 |
| P8/G50* in | 0.507 | 0.486 | 0.481 | +0.021 [-0.001, +0.044] 10/15 | +0.005 [-0.024, +0.033] 8/15 |
| P2/G10 held | 0.245 | 0.245 | 0.149 | +0.000 [-0.051, +0.051] 7/15 | +0.095 [+0.055, +0.135] 13/15 |
| P4/G10 held | 0.061 | 0.065 | 0.020 | -0.004 [-0.026, +0.019] 7/15 | +0.044 [+0.028, +0.061] 15/15 |

Reading. The two Phase 3.z effects separate cleanly. (1) The in-distribution gain at high load
(P4/P8/P16) needs learned frequencies: with $\omega$ fixed, ChordNet falls to the GRU-transport
level. (2) The held-out gain (P2/P4) survives with fixed $\omega$: it comes from the oscillator
bank structure itself (damped second-order transport, excitation scaling, $x/v$ pair), not
from frequency learning. Both are small; held-out accuracy stays low in absolute terms.
Fixed-$\omega$ throughput 6.3k tok/s. Next isolation candidate for effect (2): $\omega^2$
excitation scaling off (`excitation_scaling: none`), fixed and learned $\omega$.

**Excitation-scaling ablation (pre-registered 2026-12-14).** New option
`excitation_scaling: constant`: one fixed scalar $s = \mathrm{mean}_i\,\mathrm{clamp}(\omega_{i,0}^2)$
for every mode (computed at init, not trained). It removes the per-mode $\omega^2$
equalisation while keeping the overall drive RMS, so the comparison stays in the same numerical
regime (`none` would drive modes with $s=1$, giving state amplitudes ~$10^{-2}$-$10^{-3}$ (squared EMA near the
normaliser $\varepsilon = 10^{-6}$); a different regime, not run). Arms, seeds 0-14, Experiment B:
constant + fixed $\omega$, constant + learned $\omega$; compared with the existing $\omega^2$ arms.
Logged per run: end-of-sequence $x$/$v$ RMS and mean drive scale (`stability` entry).
Primary endpoints: held-out P2/G10 (bank structure; constant+fixed vs $\omega^2$+fixed) and
in-dist P8/G10 (frequency learning; constant+learned vs $\omega^2$+learned); 95% paired
t-intervals, 14 df. If the held-out gain disappears under `constant`, per-mode $\omega^2$
excitation is its mechanism.

**Excitation-scaling result (2026-12-14, seeds 0-14; run dirs
`outputs/expB_assoc_chordnet_const_*`).** Mean accuracy, gap 10:

| arm | P4 in | P8 in | P16* in | P2 held | P4 held | train tok/s |
|---|---|---|---|---|---|---|
| $\omega^2$ + learned $\omega$ (ChordNet) | 0.787 | 0.553 | 0.323 | 0.245 | 0.061 | 5.2k |
| $\omega^2$ + fixed $\omega$ | 0.768 | 0.529 | 0.306 | 0.245 | 0.065 | 6.3k |
| constant + learned $\omega$ | 0.688 | 0.449 | 0.273 | 0.194 | 0.041 | 5.1k |
| constant + fixed $\omega$ | 0.422 | 0.277 | 0.179 | 0.065 | 0.004 | 5.5k |
| `chordnet_rnn` (GRU transport) | 0.778 | 0.523 | 0.305 | 0.149 | 0.020 | 27.2k |

Primary endpoints (paired, 95% t-interval, 14 df, wins):
- held-out P2/G10, $\omega^2$+fixed - constant+fixed: **+0.179 [+0.144, +0.215]**, 15/15.
- in-dist P8/G10, $\omega^2$+learned - constant+learned: **+0.104 [+0.072, +0.137]**, 15/15.

Other: constant+fixed is below `chordnet_rnn` in every cell (P8 -0.245 [-0.264, -0.227], 0/15).
Constant+learned recovers part of the loss (vs constant+fixed P8 +0.172, 15/15) but stays below
`chordnet_rnn` in-dist (P8 -0.074 [-0.106, -0.041]) and slightly above it held-out (P2 +0.044
[+0.001, +0.087]).

Reading. Per-mode $\omega^2$ excitation scaling is the mechanism behind both Phase 3.z effects,
and more: without it the oscillator bank is much worse than a GRU cell. With
$s_i = \omega_i^2$ the driven steady-state displacement $x_i \approx s_i \tanh(u_i)/\omega_i^2$ is
the same order for every mode, so all frequencies contribute; with one constant $s$, low-frequency
modes dominate and high-frequency modes are near-silent. Learning $\omega$ partly compensates
(it can move modes), which matches the frequency-learning effect found above. Caveat: the control
matches the mean drive, not per-mode amplitudes, and end-of-sequence $x$ RMS was logged only for
the constant arms (0.25 fixed, 0.09 learned), so the amplitude explanation is a hypothesis, not
measured for the $\omega^2$ arms. Next isolation, if pursued: log per-mode amplitudes for the
$\omega^2$ arms, and test whether equal per-mode response amplitude alone (any scaling that
equalises $x_i$) reproduces the gain.

**Equal-response control (pre-registered 2026-12-14).** `excitation_scaling: calibrated`: fixed
per-mode $s_i$ chosen at init so that every mode of the uncoupled bank has the same simulated
RMS response to $s_i \tanh(\mathcal N(0,1))$ per token (200 tokens, own RNG, no global RNG
consumed), equal to the mean response under $\omega^2$. At init (assoc config) per-mode response
max/min ratio: $\omega^2$ 3.3, constant 27, calibrated 1.0. Arm: calibrated + fixed $\omega$,
seeds 0-14, CPU FP32, compared with $\omega^2$+fixed and constant+fixed. Primary endpoint:
held-out P2/G10 paired difference $\omega^2$+fixed - calibrated+fixed; secondary in-dist P8/G10.
Rule: if the interval contains 0 and calibrated+fixed - constant+fixed is positive, balanced
per-mode response is the mechanism (absence of difference, not proof of equivalence). Logged:
per-mode end-of-sequence $x$ RMS, drive scale and $\omega$. Diagnostic only (no endpoint):
$\omega^2$+fixed seeds 0-4 rerun on GPU FP32 for per-mode amplitudes.

**Equal-response control: result (2026-12-15).** Seeds 0-4 and 5-14 ran in two CPU processes
(the first was stopped by host memory pressure after seed 4; seeds 5-14 rerun unchanged).
Means, G10 (in-dist P4/P8/P16, held-out P2/P4):

| arm | P4 | P8 | P16 | held P2 | held P4 |
|---|---|---|---|---|---|
| $\omega^2$ + fixed $\omega$ | 0.768 | 0.529 | 0.306 | 0.245 | 0.065 |
| calibrated + fixed $\omega$ | 0.772 | 0.525 | 0.304 | 0.217 | 0.051 |
| constant + fixed $\omega$ | 0.422 | 0.277 | 0.179 | 0.065 | 0.004 |

Paired (95% t-interval, 14 df, wins):
- primary, held-out P2, $\omega^2$+fixed - calibrated+fixed: **+0.027 [-0.029, +0.084]**, 10/15.
- secondary, in-dist P8, same: **+0.004 [-0.013, +0.022]**, 8/15.
- held-out P4, same: +0.014 [-0.008, +0.035], 7/15.
- calibrated+fixed - constant+fixed: P2 held-out +0.152 [+0.109, +0.194], P8 +0.248
  [+0.228, +0.267], held-out P4 +0.048 [+0.033, +0.062], all 15/15.

Rule met: the primary interval contains 0 and calibrated beats constant. Balanced per-mode
response at init recovers the $\omega^2$ gain; no detectable difference from $\omega^2$
(absence of evidence, not equivalence: the held-out P2 interval is wide, upper bound +0.084).

Per-mode amplitude after training (end-of-sequence $x$ RMS, max/min over modes): calibrated
6.9-26.2 (15 seeds), $\omega^2$ diagnostic 8.9-16.3 (GPU, seeds 0-4); mean $x$ RMS 0.13-0.16 in
both. Training does not keep the modes balanced. The scales $s_i$ are fixed buffers, so they act
during all of training; whether the gain needs them only early (initialisation) or throughout is
not tested (pre-registered below). Reading: the Phase 3.z advantage is a normalisation property of a
second-order bank (every mode starts audible), not evidence for resonant computation.
Isolation phase closed.

**Init-only vs persistent calibration (pre-registered 2026-12-15).** New
`excitation_scaling: calibrated_learned`: $s_i = \mathrm{clamp}(\exp(\ell_i))$ with $\ell$ a
parameter initialised at $\log$ of the calibrated scales, so the arm starts identical to
calibrated+fixed and training may move the scales (AdamW, same lr and weight decay as all other
parameters; +32 parameters). The scale cannot be folded into $U$ instead, because it multiplies
$\tanh(U e_t)$ and folding would change the saturation. Arm: calibrated_learned + fixed $\omega$,
seeds 0-14, CPU FP32, compared with calibrated+fixed (persistent). Primary endpoint: held-out
P2/G10 paired difference calibrated+fixed - calibrated_learned+fixed; secondary in-dist P8/G10.
Rule: interval contains 0 means no evidence that persistent calibration matters (init effect
suffices; absence of difference, not equivalence); interval above 0 means persistent calibration
has an ongoing role; interval below 0 means learning the scales helps. No equivalence margin
is pre-registered, so an interval containing 0 cannot show that initialisation suffices. Weight
decay acts on $\ell$ (pulls $s_i$ toward 1); this is part of the arm and is recorded, not
removed. Logged: final per-mode scale, init scale (learned/initial ratio), $x$ RMS, $\omega$ (no
intermediate checkpoints). At init the arm's scales equal calibrated to float tolerance (test).

**Init-only vs persistent calibration: result (2026-12-15).** 15 seeds, one CPU process.
Means, G10 (in-dist P4/P8/P16, held-out P2/P4): calibrated+fixed 0.772/0.525/0.304, 0.217/0.051;
calibrated_learned+fixed **0.830/0.612/0.365, 0.323/0.114**; throughput 6.8k vs 7.6k tok/s.

Paired, calibrated+fixed - calibrated_learned+fixed (95% t-interval, 14 df, wins):
- primary, held-out P2: **-0.106 [-0.146, -0.066]**, 0/15.
- secondary, in-dist P8: **-0.087 [-0.108, -0.067]**, 0/15.
- held-out P4: -0.063 [-0.088, -0.037], 0/15.

Rule: interval below 0, so learning the scales helps. Neither "init suffices" nor "fixed
persistent calibration is needed" holds: starting balanced and then letting the scales move is
best. Learned/initial scale ratio over all modes and seeds: min 0.130, median 0.190, max 0.324,
so every scale shrank about 5x ($\Delta\ell \approx -1.66$ at the median). Weight decay alone
(lr 3e-3, wd 0.01, 3000 steps, upper bound with constant lr) shrinks $\ell$ by at most about 9%,
i.e. $\Delta\ell \approx -0.4$ to $-0.6$ for $\ell \approx 4$-$6.4$, a factor of about 0.55-0.65 in
$s$. Weight decay therefore explains part of the shrinkage; the rest comes from the loss gradient.
The two are not separated in this run. End-of-sequence $x$ RMS 0.060-0.072
(calibrated+fixed 0.13-0.16); per-mode max/min 6.8-24.0.

Exploratory, not pre-registered, unpaired against earlier tables: calibrated_learned+fixed means
are above $\omega^2$+learned (P8 0.553, held-out P2 0.245) and `chordnet_rnn` (0.523, 0.149) in
every reported cell. A paired comparison against those arms needs its own pre-registration.
Reading: the initial per-mode balance matters (constant falls far behind), and the trained model
prefers about 5x smaller drive than the calibrated or $\omega^2$ scale, i.e. the default drive is
too strong. Open: whether a learned global gain on $\omega^2$ scales gives the same gain.

**Global gain vs per-mode scales (pre-registered 2026-12-15).** Question: is the gain from
calibrated_learned a single global drive reduction, or per-mode adaptation? New mode
`excitation_scaling: calibrated_global`: $s_i = \mathrm{clamp}(s_i^{\mathrm{cal}}\,e^{g})$, one
learned scalar $g$ initialised at 0 (identical to calibrated+fixed at init, test). New config
`oscillator.scale_decay: false` puts the learned scale parameters ($\ell_i$ or $g$) at weight
decay 0 (other parameters unchanged), so the weight-decay confound of the previous run is removed.
Arms (fixed $\omega$, seeds 0-14, CPU FP32, G10): A = calibrated_global, no scale decay; B =
calibrated_learned (per-mode), no scale decay. Existing arms for reference: C = calibrated+fixed,
D = calibrated_learned with scale decay 0.01.
Primary endpoint: held-out P2/G10 paired difference B - A (per-mode minus global). Secondary:
in-dist P8/G10 B - A; A - C (does a global gain alone help; P2 and P8); B - D (effect of weight
decay on the scales; P2 and P8). Rule for B - A: interval above 0 means per-mode adaptation
matters beyond a global gain; interval containing 0 means no evidence that it does (absence of
difference, not equivalence; no margin pre-registered); below 0 means the global gain is better.
Logged: $g$ and per-mode scale ratios (final/initial), $x$ RMS, per-mode $x$ RMS.
Follow-up if a variant is best: pre-registered paired comparison with `chordnet_rnn`.

**Global gain vs per-mode scales: result (2026-12-16).** A and B ran in parallel (two CPU
processes, 16 threads each), seeds 0-14. Means, G10 (in-dist P4/P8/P16, held-out P2/P4):

| arm | P4 | P8 | P16 | held P2 | held P4 | tok/s |
|---|---|---|---|---|---|---|
| A calibrated_global, no scale decay | 0.843 | 0.627 | 0.372 | 0.328 | 0.125 | 5.8k |
| B calibrated_learned, no scale decay | 0.829 | 0.602 | 0.361 | 0.328 | 0.128 | 5.8k |
| C calibrated + fixed | 0.772 | 0.525 | 0.304 | 0.217 | 0.051 | 6.8k |
| D calibrated_learned, scale decay 0.01 | 0.830 | 0.612 | 0.365 | 0.323 | 0.114 | 7.6k |

(Throughput is not comparable across rows: A and B shared the CPU.)

Paired (95% t-interval, 14 df, wins of the first arm):
- primary, held-out P2, B - A: **-0.001 [-0.073, +0.072]**, 8/15.
- in-dist P8, B - A: **-0.025 [-0.047, -0.003]**, 5/15.
- held-out P4, B - A: +0.003 [-0.035, +0.041], 8/15.
- A - C: held-out P2 +0.111 [+0.048, +0.174] 14/15; P8 +0.102 [+0.083, +0.121] 15/15;
  held-out P4 +0.074 [+0.045, +0.104] 15/15.
- B - D: held-out P2 +0.005 [-0.051, +0.060]; P8 -0.010 [-0.042, +0.021]; held-out P4 +0.015
  [-0.025, +0.055].

Rule for B - A: the primary interval contains 0, so there is no evidence that per-mode adaptation
matters beyond a global gain (absence of difference, not equivalence; the interval is wide). The
secondary P8 interval is below 0: per-mode scales are slightly worse than one global gain in
distribution. A - C: one learned global gain alone gives the whole improvement over fixed
calibrated scales. B - D: weight decay on the scales has no detectable effect, so the earlier
shrinkage was driven by the loss.

Learned values: A global gain $e^{g}$ 0.141-0.158 (median 0.150) across seeds, very consistent;
B per-mode final/initial ratios 0.152-0.486 (median 0.237), within-seed max/min 1.94-2.92.
End-of-sequence $x$ RMS: A 0.053-0.061, B 0.066-0.081.

Reading: the mechanism is (1) a balanced per-mode drive at init (calibrated or $\omega^2$) and
(2) an overall drive about 6-7x smaller than the default. Per-mode learned adaptation adds
nothing measurable. Simplest best variant so far: calibrated scales times one learned gain. The
consistent learned gain (0.15 +/- 0.01) suggests that a fixed scale of about 0.15x calibrated
might do as well; untested.

**Fixed gain vs learned global gain (pre-registered 2026-12-16).** New config
`oscillator.excitation_gain` (default 1.0, only with `excitation_scaling: calibrated`):
$s_i = \mathrm{clamp}(\gamma\, s_i^{\mathrm{cal}})$ with fixed $\gamma$. Arm E: calibrated,
$\gamma = 0.15$ (median learned gain of arm A, rounded), fixed $\omega$, seeds 0-14, CPU FP32,
two processes (seeds 0-7, 8-14). Compared with A (learned global gain, starts at 1).
Primary endpoint: held-out P2/G10 paired difference A - E; secondary in-dist P8/G10 A - E, and
E - C. Rule: interval containing 0 means no evidence that learning the gain matters beyond the
right fixed scale (absence of difference, not equivalence); above 0 means learning the gain
helps (e.g. a large drive early in training is useful); below 0 means the fixed scale is better.
Caveat: $\gamma$ was chosen from arm A's results on the same seeds, so E is not independent of A.
Then (separate, analysis only): paired comparison of the better of A/E with the existing
`chordnet_rnn` seeds 0-14 at held-out P2/G10 (primary) and P8/G10, if its config and evaluation
are identical; otherwise it is rerun.

**Fixed gain vs learned global gain: result (2026-12-16).** E ran in two CPU processes (seeds
0-7, 8-14). Means, G10 (in-dist P4/P8/P16, held-out P2/P4): A learned global gain
0.843/0.627/0.372, 0.328/0.125; **E fixed gain 0.15** 0.837/0.611/0.371, 0.248/0.104; C calibrated
fixed (gain 1) 0.772/0.525/0.304, 0.217/0.051.

Paired (95% t-interval, 14 df, wins of the first arm):
- primary, held-out P2, A - E: **+0.080 [+0.023, +0.137]**, 11/15.
- in-dist P8, A - E: +0.016 [-0.003, +0.035], 11/15; held-out P4 +0.021 [-0.008, +0.050];
  P16 +0.001 [-0.021, +0.023].
- E - C: P8 +0.086 [+0.066, +0.106] 15/15; P16 +0.067 [+0.044, +0.090] 15/15; held-out P4 +0.053
  [+0.025, +0.081] 15/15; held-out P2 +0.031 [-0.017, +0.079] 8/15.

Rule: the primary interval is above 0, so learning the gain helps on held-out P2 beyond the right
fixed scale. In distribution the fixed scale recovers almost all of the gain (no detectable
difference at P8/P16). Reading: the in-distribution improvement is mostly the drive level; the
held-out improvement also needs the trajectory (start at gain 1, shrink during training).
Caveat from the pre-registration applies: 0.15 was taken from A on the same seeds.

**Learned global gain vs `chordnet_rnn` (analysis only, existing runs, 2026-12-16).** The
`chordnet_rnn` runs (seeds 0-2 and 3-14) differ from arm A's config only in oscillator fields,
which the GRU transport does not use; evaluation is identical, so they were not rerun. Paired,
A - `chordnet_rnn`:
- primary, held-out P2: **+0.179 [+0.123, +0.235]**, 14/15.
- in-dist P8: **+0.104 [+0.081, +0.127]**, 15/15; P16 +0.067 [+0.046, +0.089] 15/15; held-out P4
  +0.105 [+0.075, +0.135] 15/15.
- E - `chordnet_rnn`: held-out P2 +0.099 [+0.032, +0.165] 12/15; P8 +0.088 [+0.067, +0.109] 15/15.

The oscillator bank with balanced, correctly scaled drive beats the same pipeline with a GRU-cell
transport by a clear margin in every cell (Phase 3.z margin was +0.031 at P8 with $\omega^2$
scaling). Throughput is unchanged: about 5-7k vs 27k tok/s. The task, model size and seeds are
the Experiment B setup only; transfer to other tasks is untested. Next: test the
same comparison on a new task before any CNRM work (direction decision, needs the user).

**Pre-registration: Experiment B2, temporal XOR (owner go 2026-12-16; task §12.4, `configs/xor.yaml`).**
Pilot (seed 100, not a registered seed; `outputs/expB2_xor_pilot_*`): both A and `chordnet_rnn`
reach 1.0 at $g \le 8$ by step 250-500, so the trained range has no discriminating power; at
$g$ = 16 / 32 the pilot gave A 1.000 / 0.797 and `chordnet_rnn` 0.818 / 0.475. From the pilot,
`eval_gaps` gained 64; nothing else changed. Arms, seeds 0-4 each, identical sequences:
A = `calibrated_global`, fixed $\omega$, scale_decay false; E = `calibrated` with
`excitation_gain` 0.15, fixed $\omega$; R = `chordnet_rnn` (default config). Primary endpoint:
A - R accuracy at $g$ = 32, paired 95% t-interval (4 df, t = 2.776). Secondary: A - R at
$g$ = 16 and 64; A - E and E - R at 16 / 32 / 64; seeds with accuracy $\ge 0.9$ at $g$ = 32
per arm. 5 seeds is a direction check: an interval crossing 0 is reported as inconclusive,
not as no effect. No tuning after these runs.

**Result, Experiment B2** (`outputs/expB2_xor_chordnet_{calglobal,calgain015}_20261216-084638`,
`outputs/expB2_xor_chordnet_rnn_20261216-093221`; seeds 0-4). Mean accuracy at $g$ = 4 / 8 / 16 / 32 / 64:
A 1.000 / 1.000 / 1.000 / 1.000 / 0.924; E 1.000 / 1.000 / 0.998 / 0.887 / 0.659;
R 1.000 / 1.000 / 0.969 / 0.759 / 0.543. Seeds $\ge 0.9$ at $g$ = 32: A 5/5, E 4/5, R 0/5.
- **Primary, A - R at $g$ = 32: +0.241 [+0.155, +0.326], 5/5.**
- A - R: $g$ = 16 +0.031 [-0.042, +0.103] 3/5; $g$ = 64 +0.381 [+0.192, +0.570] 5/5.
- A - E: 16 +0.002 [-0.003, +0.006]; 32 +0.113 [-0.141, +0.367] 4/5 (inconclusive); 64 +0.264 [+0.002, +0.527] 5/5.
- E - R: 16 +0.029; 32 +0.128 [-0.073, +0.329] 4/5; 64 +0.116 [-0.072, +0.305] 3/5 (inconclusive).
- Learned global gain $e^g$: 0.326-0.596 (Experiment B: 0.141-0.158). Throughput A 5.8k, R 31.4k tok/s.

On a second task with a different demand (hold two bits through distractors and combine them),
the learned-gain oscillator bank again beats the same pipeline with a GRU-cell transport, here
in length extrapolation: inside the trained range all arms are perfect. The fixed gain 0.15,
taken from Experiment B, is weaker than the learned gain at $g$ = 64, and the learned gain lands
at a different value on this task, so the right drive level is task-dependent and learning it
matters. Limits: 5 seeds, one model size, extrapolation only (no in-range difference), and the
GRU cell is one transport control, not a tuned GRU baseline. Next step is an owner decision.

**Pre-registration: Experiment B2 replication to 15 seeds (owner go 2026-12-16).** Arms A and R
only, seeds 5-14 added to seeds 0-4, identical config, code and evaluation; no change of
architecture or hyperparameters. Primary: A - R at $g$ = 32 over seeds 0-14, paired 95%
t-interval (14 df, t = 2.145). Secondary: A - R at $g$ = 16 and 64; seeds 5-14 alone at
$g$ = 32 (replication without the seeds that set the endpoint); seeds $\ge 0.9$ at $g$ = 32.

**Result, replication** (`outputs/expB2_xor_chordnet_{calglobal,rnn}_rep_{a,b}_*` plus the seeds
0-4 runs). Mean accuracy over 15 seeds at $g$ = 16 / 32 / 64: A 1.000 / 0.942 / 0.727;
R 0.938 / 0.692 / 0.518. Seeds $\ge 0.9$ at $g$ = 32: A 9/15, R 2/15.
- **Primary, A - R at $g$ = 32, 15 seeds: +0.250 [+0.158, +0.342], 14/15.**
- Seeds 5-14 alone at $g$ = 32: +0.254 [+0.110, +0.399] (9 df), 9/10.
- $g$ = 16: +0.062 [+0.016, +0.108] 11/15; $g$ = 64: +0.208 [+0.115, +0.301] 13/15.
- Learned gain $e^g$ 0.27-0.63.

The advantage replicates on new seeds with the same size. A is less uniform than the first five
seeds suggested (9/15 rather than 5/5 above 0.9 at $g$ = 32), and both arms approach chance at
$g$ = 64. Together with Experiment B, the learned-gain oscillator bank beats the GRU-cell
transport on two structurally different tasks, at one model size.

**Pre-registration: Experiment B2, unequal gaps (owner go 2026-12-16).** `eval_gap_triples`
adds evaluation cells with different $(g_1, g_2, g_3)$: (8, 16, 32), (16, 32, 64), (32, 8, 64).
$g_2$ is the time the first bit must be held while distractors arrive; $g_1$ and $g_3$ are
distractors before the first bit and after the second. Training, config and arms are unchanged
(A and R, seeds 0-14); the models are retrained because the earlier runs saved no weights, and
from now on trained weights are saved per seed. Primary: A - R on the mean accuracy over the
three triples, 15 seeds, paired 95% t-interval (14 df). Secondary: A - R per triple; and a
reproducibility check: the equal-gap cells must match the earlier B2 runs (same seeds and
generators, CPU), any difference is reported.

**Result, unequal gaps** (`outputs/expB2_xor_chordnet_{calglobal,rnn}_tri_{a,b}_*`, weights saved per
seed). Mean accuracy at (8, 16, 32) / (16, 32, 64) / (32, 8, 64): A 0.967 / 0.892 / 0.898;
R 0.753 / 0.536 / 0.549.
- **Primary, A - R on the three-triple mean: +0.307 [+0.236, +0.377], 15/15.**
- Per triple: (8, 16, 32) +0.214 [+0.106, +0.322] 13/15; (16, 32, 64) +0.356 [+0.274, +0.438] 15/15;
  (32, 8, 64) +0.350 [+0.264, +0.435] 15/15.
- Reproducibility: every equal-gap cell of the retrained runs equals the earlier B2 runs exactly
  (max abs difference 0.0, A and R, 15 seeds).

The advantage holds when the three gaps differ. A keeps 0.89-0.90 on triples with 64 distractors
in one segment and a total length of 104-116, while R is near chance there; on equal gaps of 64
(length 196) A dropped to 0.727, so total length, not only the longest segment, limits A.

**Pre-registration: hold time vs total length (2026-12-16, evaluation only, saved weights of the
unequal-gap runs, A and R, 15 seeds; `experiments/xor_eval_ckpt.py`).** Two families separate the
time the first bit must be held ($g_2$) from padding before and after ($g_1 = g_3$):
F1, fixed hold $g_2$ = 32, padding $g_1 = g_3 \in$ {0, 16, 32, 64, 96};
F2, fixed total gap 96, hold $g_2 \in$ {8, 32, 64, 96} with $g_1 = g_3 = (96 - g_2)/2$.
Check cell (16, 32, 64) must reproduce the training-run evaluation exactly. Reported per arm:
mean accuracy per cell, paired A - R per cell (14 df). Question: within A, is the drop larger
along F1 (padding at fixed hold) or along F2 (longer hold at fixed length)? Descriptive; no
primary endpoint, no training.

**Result, hold time vs total length** (`outputs/expB2_xor_lengths.json`). Check cell (16, 32, 64)
reproduces exactly (max abs difference 0.0). Mean accuracy A / R, A - R (15 seeds):

| cell $(g_1, g_2, g_3)$ | A | R | A - R |
|---|---|---|---|
| F1 (0, 32, 0) | 1.000 | 0.995 | +0.005 [-0.002, +0.012] 4/15 |
| F1 (16, 32, 16) | 0.996 | 0.853 | +0.144 [+0.083, +0.205] 13/15 |
| F1 (32, 32, 32) | 0.942 | 0.692 | +0.250 [+0.158, +0.342] 14/15 |
| F1 (64, 32, 64) | 0.841 | 0.543 | +0.297 [+0.195, +0.399] 14/15 |
| F1 (96, 32, 96) | 0.607 | 0.516 | +0.091 [-0.018, +0.200] 10/15 |
| F2 (44, 8, 44) | 0.921 | 0.643 | +0.278 [+0.186, +0.371] 15/15 |
| F2 (32, 32, 32) | 0.942 | 0.692 | +0.250 [+0.158, +0.342] 14/15 |
| F2 (16, 64, 16) | 0.957 | 0.779 | +0.178 [+0.084, +0.272] 12/15 |
| F2 (0, 96, 0) | 0.938 | 0.822 | +0.116 [+0.029, +0.202] 9/15 |

Holding the bit is not what fails. At a fixed total length (F2) A stays at 0.92-0.96 whatever
the hold time, up to 12x the trained maximum, and even R holds a bit through 96 distractors at
0.822 when there is no padding. Accuracy falls with padding at a fixed hold (F1): distractors
before the first bit and after the second cost more than distractors between the bits. Both arms
degrade the same way, and A degrades more slowly. Hypothesis for later work (not tested here):
long distractor stretches drive the state (oscillator amplitudes, EMA normalizer, memory) away
from the region seen in training, so the readout fails, not the storage of the bit; compare the
Phase 2d probe result where the readout, not $m$, failed first.

**Pre-registration: linear probes on the final XOR state (2026-12-16; saved weights, A and R,
15 seeds; `experiments/xor_probe.py`).** Cells F1 (0, 32, 0), (32, 32, 32), (64, 32, 64),
(96, 32, 96). State after ANSWER; features $m$, $[\hat x, \hat v]$ and all three; targets bit $a$,
bit $b$ and $a \oplus b$; logistic regression, L2 chosen on validation, 2048 / 512 / 1024
train / val / test sequences per cell from generators disjoint from training and evaluation.
Probes are fitted per cell and, for transfer, on (0, 32, 0) and tested on each cell.
Reading: if per-cell probes for $a$ and $b$ stay high where model accuracy falls, the
information is still in the state and the readout fails (drift); if they fall with the model,
the information is lost during the distractors. Descriptive; no model training.

**Result, final-state probes** (`outputs/expB2_xor_probe_{A,R}.json`, 15 seeds, means). Model
accuracy vs per-cell probe on all features for $a$ / $b$ / $a \oplus b$, and the transfer probe
for $a \oplus b$ (fitted on (0, 32, 0)):

| cell | A model | A per-cell a / b / xor | A transfer xor | R model | R per-cell a / b / xor | R transfer xor |
|---|---|---|---|---|---|---|
| (0, 32, 0) | 1.000 | 1.000 / 1.000 / 1.000 | 1.000 | 0.996 | 1.000 / 1.000 / 1.000 | 1.000 |
| (32, 32, 32) | 0.940 | 0.999 / 0.999 / 1.000 | 0.900 | 0.691 | 0.999 / 0.999 / 1.000 | 0.717 |
| (64, 32, 64) | 0.832 | 0.988 / 0.993 / 0.996 | 0.736 | 0.516 | 0.981 / 0.997 / 0.996 | 0.535 |
| (96, 32, 96) | 0.612 | 0.924 / 0.977 / 0.945 | 0.597 | 0.521 | 0.966 / 0.994 / 0.987 | 0.523 |

Per feature set (xor, per-cell): A $m$ 1.000 / 1.000 / 0.989 / 0.928, A $[\hat x, \hat v]$
0.887 / 0.698 / 0.672 / 0.643; R $[\hat x, \hat v]$ (GRU hidden) 1.000 / 0.999 / 0.994 / 0.981,
R $m$ 1.000 / 0.996 / 0.946 / 0.895.

The information is not lost. In both arms the final state still holds both bits and their XOR
almost perfectly where the model itself is near chance (R at (64, 32, 64): model 0.516, probe
0.996). A probe fitted on the short cell degrades exactly like the model, so the state moves with
the padding length to a region the trained readout does not cover: the failure is drift of the
representation, not storage, as in Phase 2d. In A the answer sits in the memory $m$, not in the
oscillator state; in R it sits in the GRU hidden state. A drifts more slowly than R. Implication
for later work (not tested): a readout or normalization that is invariant to padding length
should recover most of the lost accuracy in both arms, so it is a confound to fix before any
memory redesign such as CNRM.

**Pre-registration: pooled probe (2026-12-16; same weights, cells, splits and features).** One
probe per target and feature set is fitted on the train / val splits of all four cells together
and tested on each cell's test split (no test data in fitting). If it stays near the per-cell
probes at every padding length, a single fixed linear readout exists for all lengths and the
trained readout fails to use it; if it falls toward the transfer probe, the encoding itself
changes with length. Same rerun also reproduces the per-cell and transfer numbers.

**Result, pooled probe** (`outputs/expB2_xor_probe_pooled_{A,R}.json`; per-cell and transfer numbers
reproduce exactly, max abs difference 0.0). $a \oplus b$, all features, mean of 15 seeds, at padding
0 / 32 / 64 / 96: A model 1.000 / 0.940 / 0.832 / 0.612, pooled probe 1.000 / 0.999 / 0.993 / 0.939
(per-cell 1.000 / 1.000 / 0.996 / 0.945); R model 0.996 / 0.691 / 0.516 / 0.521, pooled probe
1.000 / 0.998 / 0.992 / 0.981 (per-cell 1.000 / 1.000 / 0.996 / 0.987). Pooled on $m$ alone: A
1.000 / 0.999 / 0.982 / 0.917, R 1.000 / 0.972 / 0.898 / 0.819; on the transport state alone:
A 0.768 / 0.648 / 0.649 / 0.625, R 1.000 / 0.986 / 0.977 / 0.952.

One fixed linear readout of the final state solves XOR at every padding length in both arms, almost
as well as a probe fitted per length. The encoding does not change in kind with length; the state
moves within a region a single linear map can still separate, and the trained readout, fitted only
on padding $\le 8$, does not cover it. The length failure is therefore a readout generalization
problem of the training distribution, shared by both arms, and not a storage limit. In A the
decodable answer is in $m$; the oscillator state alone carries little of it. This weakens the
case that the A - R gap at long lengths reflects better storage in oscillators: it reflects a
readout that stays valid over a wider range. Next step is an owner decision.

**Pre-registration: Experiment B3, long-padding training (owner go 2026-12-16; `configs/xor_long.yaml`).**
The pooled probe says both arms store the answer and only the trained readout fails at lengths
outside training. B3 removes that confound: retrain with each gap segment $g \sim U[0, 32]$
instead of $U[0, 8]$, everything else identical to B2 (model, 3000 steps, batch 64, lr, arms A
and R, seeds 0-14, checkpoints saved). A step now holds about 3.3 times more tokens on average.
Devices: one job queue (`experiments/xor_queue.py`), two CPU workers and one GPU worker. A jobs
run on CPU only (A is about 5 times slower on the GPU, see measurement 2026-12-16); R jobs run
on whichever worker is free, CPU or GPU. The device of every run is recorded. GPU and CPU
numerics differ, so a seed run on the GPU is not bitwise comparable to the same seed on CPU;
seeds stay paired between arms.

Evaluation: built-in cells (equal $g \in \{4, 8, 16, 32, 64\}$ and the three unequal triples),
plus from checkpoints (`xor_eval_ckpt.py`) the padding cells (0,32,0), (32,32,32), (64,32,64),
(96,32,96) and equal $g = 96$ and $g = 128$. Paired 95% t-intervals, 15 seeds ($t = 2.145$).

- **Primary endpoint:** A - R accuracy at equal $g = 64$, twice the trained maximum per segment.
- **Secondary:** both arms at $g = 32$ (edge of training range); A - R at (96,32,96), mean of
  the three triples, $g = 96$ and $g = 128$; each arm compared with its B2 counterpart.
- **Reading:** (1) if A - R at $g = 64$ has a CI that includes 0, the B2 advantage of A was the
  range of its readout, and on this task there is no evidence that oscillators store better;
  (2) if the CI is above 0, A extrapolates further beyond its training range even when the readout
  was trained on long padding, and the advantage survives the confound; (3) if below 0, R is
  better. If either arm is below 0.95 at $g = 32$, the training range was not learned and the
  comparison beyond it is reported but not interpreted.

**Result, B3** (`outputs/expB2_xor_b3_{A,R}_seed*`, queue `outputs/q_b3`; all 30 runs completed,
A on CPU, R on GPU and CPU). Training failed in both arms: 14 of 15 seeds per arm stay at chance
at every cell, including $g = 4$ (A seed 9 and R seed 12 reach 1.000). Means at $g = 4 / 32 / 64$:
A 0.534 / 0.532 / 0.541, R 0.532 / 0.537 / 0.535; A - R at $g = 64$ +0.006 [-0.101, +0.113].
By the pre-registered rule (below 0.95 at $g = 32$) the A - R comparison is not interpreted. With
gaps up to 32 from the first step, the bits are too rare a signal among distractors for either
arm to find in 3000 steps; B2 with $U[0, 8]$ learned in under 250 steps. The readout confound is
therefore not yet removed. A follow-up needs a curriculum (start at $U[0, 8]$, widen to
$U[0, 32]$) or more steps; that is a new pre-registration and an owner decision.

**Pre-registration: Experiment B3c, curriculum (owner go 2026-12-17; `configs/xor_curriculum.yaml`).**
Same question as B3 (remove the readout confound of B2), with a curriculum so that the task is
learned first. Arms A and R, seeds 0-14 paired, 3000 steps, batch 64, all hyperparameters as B2;
no arm-specific tuning. Gap segments per training step: steps 1-500 $U[0, 8]$, steps 501-1000
$U[0, 16]$, steps 1001-3000 $U[0, 32]$ (`task.train_gap_schedule`). Devices: every A run on CPU,
every R run on the GPU (one device per arm; queue `experiments/xor_queue.py`). A pilot with seed
100, one run per arm, checks that the curriculum runs and learns; it is not part of the analysis
and is not used to tune either arm.

Evaluation: equal $g \in \{4, 8, 16, 32, 64, 96, 128, 192, 256\}$ and the three unequal triples at
the end; equal $g \le 64$ at steps 500 and 1000. Checkpoints (model and optimizer) at steps 500,
1000 and 3000. No manual stop between phases; a failed phase is diagnosed afterwards from these.
Paired 95% t-intervals, 15 seeds ($t = 2.145$).

- **Validity:** both arms must have mean accuracy $\ge 0.95$ at $g = 32$. Otherwise the range was
  not learned and the comparison beyond it is reported but not interpreted.
- **Primary endpoint:** A - R accuracy at equal $g = 128$ (4 times the trained maximum, the same
  ratio as B2), on all 15 pairs. Seeds that did not learn are not removed.
- **Secondary:** number of learned seeds per arm ($g = 32 \ge 0.95$); A - R on the pairs where
  both learned; A - R at $g = 64, 96, 192, 256$ and the mean of the triples. $g = 192$ and
  $g = 256$ are extreme-extrapolation checks and are not used to select a result.
- **Cost, per arm:** training tokens, steps, training time, tokens per second, parameters, peak
  VRAM (GPU runs).
- **Probe, after training:** the pooled linear probe of B2 on the new checkpoints, same splits
  (fit and test data disjoint), features $m$ / transport state / all, padding cells (0,32,0),
  (32,32,32), (64,32,64), (96,32,96).
- **Reading:** CI above 0: the advantage of A survives training on long padding. CI includes 0:
  the B2 advantage was the range of the readout; no evidence on this task that the oscillator
  transport extrapolates better. CI below 0: R is better. In every case the claim is limited to
  this oscillator-transport configuration against the same pipeline with a GRU cell; R is not a
  tuned GRU baseline. If A does not win, the result is analysed; no new task is chosen to find a
  win.
- **Separate, later:** arm A with `memory.mode=disabled`, because in B2 the answer was decodable
  from $m$ and only weakly from the oscillator state.

**Result, B3c** (`outputs/expB2_xor_b3c_{A,R}_seed*`, queue `outputs/q_b3c`, probes
`outputs/expB2_xor_probe_b3c_{A,R}.json`; all 30 runs completed, A on CPU, R on GPU). Pilot
(seed 100): both arms 1.000 at $g = 32$, gate passed. Validity holds: all 15 seeds learn in both
arms ($g = 32$: A 1.000, R 1.000). Mean accuracy:

| $g$ | 32 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|
| A | 1.000 | 0.925 | 0.705 | 0.531 | 0.474 | 0.452 |
| R | 1.000 | 0.856 | 0.750 | 0.709 | 0.648 | 0.584 |

**Primary endpoint: A - R at $g = 128$ = -0.178 [-0.334, -0.021], A above R in 3 of 15 pairs. R is
better** (reading 3). Secondary, A - R: $g = 64$ +0.069 [-0.052, +0.191] (8/15); $g = 96$ -0.045
[-0.198, +0.107] (7/15); $g = 192$ -0.174 [-0.327, -0.022] (3/15); $g = 256$ -0.133
[-0.266, +0.001] (5/15); mean of the triples +0.032 [-0.017, +0.081] (triples: A 1.000 / 1.000 /
1.000, R 1.000 / 0.947 / 0.957). "Both learned" equals all pairs. At the end of phase 1 / phase 2
(steps 500 / 1000), $g = 32$: A 0.825 / 0.963, R 0.625 / 0.956. Per seed at $g = 128$ A is at
chance in 11 seeds, 0.61-0.76 in three and 0.004 in seed 10 (the answer is inverted, also 0.00 at
$g = 256$); R is 1.00 in four seeds, 0.75-0.78 in three and near chance in eight.

Cost per seed, identical data (8 082 112 training tokens, 3000 steps): A 146 734 parameters,
2356 s training at 3446 tok/s (CPU, 8 processes of 4 threads in parallel); R 144 716 parameters,
825 s at 10 246 tok/s (GPU, 2 processes in parallel), peak VRAM 247 MB reserved. Devices differ
between arms, so the times are not an architecture speed comparison.

Pooled probe, $a \oplus b$, padding 0 / 32 / 64 / 96 with hold 32: A model 1.000 / 1.000 / 0.976 /
0.861, pooled probe on all features 1.000 / 1.000 / 1.000 / 0.999, on $m$ 1.000 / 1.000 / 1.000 /
0.999, on the oscillator state 0.741 / 0.616 / 0.627 / 0.588; R model 1.000 / 1.000 / 0.899 /
0.811, pooled probe on all 1.000 at every cell, on $m$ 1.000 / 1.000 / 0.999 / 0.980, on the GRU
state 1.000 at every cell. A - R model accuracy at (64,32,64) +0.077 [-0.025, +0.180], at
(96,32,96) +0.051 [-0.080, +0.182].

Reading. (1) The curriculum fixes B3: both arms learn the range in every seed. (2) With the readout
trained on long padding, the B2 advantage of A is gone. Up to about twice the trained length the
arms do not differ; at four times and beyond R is better and A falls to chance. The B2 result
(A - R +0.250 at $g = 32$) was therefore a property of how far a readout trained on short padding
stays valid, not of storage. (3) The answer is still linearly decodable at every tested length in
both arms, so the failures remain readout failures. In A it is in $m$ and only weakly in the
oscillator state; in R it is fully in the GRU state as well. On this task there is no evidence
that the oscillator transport stores or extrapolates better than a GRU cell in the same pipeline,
and at long lengths the evidence is against it. R is still not a tuned GRU baseline. Open:
arm A with `memory.mode=disabled`. Next step is an owner decision.

**Pre-registration: Experiment B3d, transport without memory (2026-12-18; step 6 of the plan the
owner accepted on 2026-12-17, run in the compute window given until 07:00).** Question: can the
transport alone carry the task, or does the pipeline work through the memory $m$? Design 2 x 2:
transport (oscillators / GRU cell) x memory (on / off). The memory-on cells are the B3c runs; B3d
adds arms **A0** and **R0**: arms A and R with `memory.mode=disabled` (no read, no update; the
decoder sees only the pair features of the transport state). Everything else as B3c: curriculum,
3000 steps, seeds 0-14 (paired with B3c and between arms), evaluation cells, checkpoints, devices
(A0 on CPU, R0 on GPU). No pilot: not learning is an outcome here, not a setup failure.

- **Primary endpoint 1 (can it learn):** per arm, mean accuracy at $g = 32$ and the number of
  seeds with $g = 32 \ge 0.95$; A0 - R0 at $g = 32$, paired, 15 seeds.
- **Primary endpoint 2 (extrapolation):** A0 - R0 at $g = 128$, on all 15 pairs; interpreted only
  if both arms have mean $\ge 0.95$ at $g = 32$.
- **Secondary:** effect of the memory within each transport (A0 - A, R0 - R from B3c, paired) at
  $g = 32$, 64, 128; A0 - R0 at the other cells; phase evaluations at steps 500 and 1000; pooled
  probe on the transport state of the new checkpoints; cost per arm as in B3c.
- **Reading:** A0 learns and R0 does not: evidence that the oscillator transport carries
  information a GRU cell does not, on this task. Both learn: the oscillator dynamics are not
  needed for this task; endpoint 2 then compares them. Neither learns: the pipeline depends on
  the memory in both transports. R0 learns and A0 does not: the oscillator transport alone is
  the weaker carrier. No new mechanism is added to rescue an arm.

**Result, B3d** (`outputs/expB2_xor_b3d_{A0,R0}_seed*`, queue `outputs/q_b3d`, probes
`outputs/expB2_xor_probe_b3d_{A0,R0}.json`; all 30 runs completed, A0 on CPU, R0 on GPU).

| arm | learned ($g = 32 \ge 0.95$) | $g = 32$ | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| A0 (oscillators, no memory) | 3 / 15 (seeds 2, 5, 6) | 0.589 | 0.598 | 0.572 | 0.498 | 0.500 | 0.497 |
| R0 (GRU cell, no memory) | 15 / 15 | 1.000 | 0.891 | 0.775 | 0.686 | 0.611 | 0.595 |

**Primary endpoint 1: A0 - R0 at $g = 32$ = -0.411 [-0.529, -0.293], A0 above R0 in 0 of 15
pairs.** This is the fourth pre-registered outcome: R0 learns and A0 does not; the oscillator
transport alone is the weaker carrier. Endpoint 2 is not interpreted (A0 mean below 0.95 at
$g = 32$); reported: A0 - R0 at $g = 128$ -0.189 [-0.306, -0.071]. The 12 A0 seeds that do not
learn are at chance at every cell, also at $g = 4$ (0.45-0.53 at $g = 32$); the three that learn
are at chance at $g = 128$ (0.45-0.50).

Effect of the memory within a transport (paired with B3c). Oscillators, A0 - A: $g = 32$ -0.411
[-0.529, -0.293], $g = 64$ -0.328 [-0.447, -0.209], $g = 128$ -0.033 [-0.126, +0.060] (both at
chance). GRU cell, R0 - R: $g = 32$ +0.000, $g = 64$ +0.035 [-0.083, +0.152], $g = 128$ -0.022
[-0.195, +0.151]. The GRU pipeline does not need the memory on this task; the oscillator pipeline
does. Phase evaluations at steps 500 / 1000, $g = 32$: A0 0.514 / 0.605, R0 0.764 / 0.990.
Learned gain in A0 0.74-0.96 (with memory 0.24-0.58).

Cost per seed (8 082 112 training tokens, 3000 steps): A0 138 542 parameters, 2202 s at 3703 tok/s
(CPU, 8 processes in parallel); R0 136 524 parameters, 563 s at 14 485 tok/s (GPU, 2 processes),
peak VRAM 224 MB reserved. Devices differ between arms.

Pooled probe on the transport state, padding 0 / 32 / 64 / 96 with hold 32 (the first run of the
probe failed on loading memory-off weights; `xor_probe.py` now takes the memory mode from the
checkpoint name, rerun complete). R0: $a \oplus b$ 1.000 at every cell, model 1.000 / 1.000 /
0.978 / 0.842. A0, all 15 seeds: $a \oplus b$ 0.717 / 0.686 / 0.711 / 0.690, bit $a$ 0.819 /
0.688 / 0.637 / 0.620, bit $b$ 1.000 / 0.797 / 0.783 / 0.765, model 0.621 / 0.593 / 0.592 / 0.595.
A0 split by outcome (post hoc): the three learned seeds $a \oplus b$ 1.000 at every cell, bit $a$
1.000 / 0.979 / 0.927 / 0.819; the twelve others $a \oplus b$ 0.646 / 0.608 / 0.638 / 0.613, bit
$a$ 0.774 / 0.615 / 0.565 / 0.570, bit $b$ 1.000 / 0.746 / 0.729 / 0.706.

Reading. The 2 x 2 is: GRU cell with or without memory learns in 15/15 and extrapolates the same;
oscillators learn in 15/15 with the memory and in 3/15 without it. In most A0 seeds the first
bit is not linearly readable from the oscillator state after 32 distractors (0.77), so the
oscillator state of this configuration does not hold the bit; when a seed does learn to hold it
the task is solved in range. On this task the oscillator transport is not a carrier of
information on its own: the pipeline works through $m$, and the GRU cell does the same job
without $m$ and extrapolates further. Together with B3c this removes the two XOR results that
favoured the oscillators (B2 advantage, unequal gaps) as evidence for the transport. Limits: one
task, one oscillator configuration (N = 32, fixed $\omega$, calibrated global gain), 3000 steps;
linear probes only. Still standing from earlier phases: the advantage over the GRU cell on
associative recall (+0.104 at 8 pairs), not yet tested without memory or for a readout confound.
Next step is an owner decision.

**Pre-registration: Experiment B4, associative recall 2 x 2 (2026-12-18; owner: compute window
until 06:00 on 2026-12-19, continue without asking).** The last result that favours the oscillator
transport is A - `chordnet_rnn` on Experiment B (§12.1): in-dist P8 +0.104, held-out P2 +0.179.
B4 repeats the 2 x 2 of B3d on that task: transport (oscillators / GRU cell) x memory (on / off).
Arms: **A** (`calibrated_global`, `learn_omega=false`, `scale_decay=false`), **R**
(`chordnet_rnn`), **A0** and **R0** (the same with `memory.mode=disabled`). `configs/assoc.yaml`
unchanged, 3000 steps, seeds 0-14, paired across all four arms, every run on CPU (queue of 8
processes with 4 threads), trained weights saved. No hyperparameter is changed after the start.
A and R repeat the runs of 2026-12-14/15, which saved no weights; the thread count differs (4,
then 16), so the repeat need not be bit-identical. The new runs are used for every B4 contrast and
the difference to the old numbers is reported.

- **Primary endpoint:** A0 - R0 accuracy at in-dist P8/G10, paired, 15 seeds, 95% t-interval.
- **Secondary:** A - R at P8/G10 (replication of +0.104); memory effect per transport (A0 - A,
  R0 - R); the interaction (A - R) - (A0 - R0); the same contrasts at held-out P2/G10 and P4/G10,
  in-dist P16/G10 and P8/G50; cost per arm (tokens, time, tokens per second, parameters).
- **Probe (diagnostic, script written while the runs train, before results are read):** 16-way
  linear probe of the queried value from the final state, features $m$ / transport state / all,
  fitted on in-dist P1, P2, P4, P8 at G10 together, tested per P (also P16 and held-out) on
  disjoint data; compared with model accuracy to see whether the final state holds an answer the
  readout does not use.
- **Reading:** A0 above R0 (CI above 0): evidence for a specific advantage of the oscillator
  transport as a carrier. CI includes 0: no evidence that oscillators are needed. A0 below R0, as
  in B3d: no demonstrated memory capacity of the oscillator transport on its own. A above R but
  A0 not above R0: the advantage is an interaction of the oscillator transport with the memory
  $m$ and is isolated next. No mechanism is added to rescue an arm.

**Result, B4** (`outputs/expB_assoc_b4_{A,A0,R,R0}_seed*`, queue `outputs/q_b4`, probes
`outputs/expB_assoc_probe_b4_{A,A0,R,R0}.json`; all 60 runs completed on CPU, none failed). A power
cut on 2026-12-18 stopped the queue after A0 seeds 0-7; the 8 interrupted runs (A0 seeds 8-14, A
seed 0) were restarted from step 0 on 2026-12-19 with the same command, and their partial folders
(no `results.json`) are not used. Accuracy, mean of 15 seeds, chance 0.0625:

| arm | P1/G10 | P2/G10 | P4/G10 | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|---|---|---|
| A (oscillators, memory) | 1.000 | 0.949 | 0.840 | 0.623 | 0.374 | 0.578 | 0.312 | 0.120 |
| R (GRU cell, memory) | 1.000 | 0.921 | 0.774 | 0.530 | 0.301 | 0.482 | 0.170 | 0.021 |
| A0 (oscillators, no memory) | 0.683 | 0.442 | 0.281 | 0.192 | 0.139 | 0.139 | 0.008 | 0.001 |
| R0 (GRU cell, no memory) | 1.000 | 0.934 | 0.804 | 0.546 | 0.318 | 0.547 | 0.038 | 0.013 |

**Primary endpoint: A0 - R0 at in-dist P8/G10 = -0.355 [-0.367, -0.342], A0 above R0 in 0 of 15
pairs.** This is the third pre-registered outcome, as in B3d: no demonstrated memory capacity of
the oscillator transport on its own. Without the memory the oscillator pipeline does not solve
even one stored pair (0.683).

Secondary, paired, 95% t-interval, seeds with a positive difference:

| contrast | P8/G10 | held-out P2/G10 | held-out P4/G10 | P16/G10 | P8/G50 |
|---|---|---|---|---|---|
| A0 - R0 | -0.355 [-0.367, -0.342] 0/15 | -0.029 [-0.064, +0.005] 7/15 | -0.012 [-0.021, -0.003] 2/15 | -0.179 [-0.188, -0.170] 0/15 | -0.408 [-0.425, -0.391] 0/15 |
| A - R | +0.093 [+0.073, +0.113] 15/15 | +0.142 [+0.085, +0.200] 13/15 | +0.099 [+0.074, +0.124] 15/15 | +0.074 [+0.056, +0.091] 15/15 | +0.096 [+0.066, +0.125] 15/15 |
| A0 - A | -0.431 [-0.449, -0.413] 0/15 | -0.304 [-0.357, -0.251] 0/15 | -0.119 [-0.142, -0.096] 0/15 | -0.235 [-0.255, -0.215] 0/15 | -0.439 [-0.462, -0.416] 0/15 |
| R0 - R | +0.017 [-0.002, +0.035] 12/15 | -0.132 [-0.166, -0.098] 1/15 | -0.008 [-0.017, +0.002] 5/15 | +0.018 [+0.004, +0.031] 11/15 | +0.064 [+0.043, +0.086] 13/15 |
| (A - R) - (A0 - R0) | +0.448 [+0.425, +0.470] 15/15 | +0.172 [+0.109, +0.235] 13/15 | +0.111 [+0.085, +0.137] 15/15 | +0.253 [+0.232, +0.274] 15/15 | +0.504 [+0.471, +0.537] 15/15 |

A - R replicates: +0.093 at P8 (2026-12-16: +0.104 [+0.081, +0.127]) and +0.142 at held-out P2
(+0.179 [+0.123, +0.235]). New minus old runs, same seeds: A P8 -0.004 [-0.019, +0.011], held-out
P2 -0.016 [-0.059, +0.026]; R P8 +0.007 [-0.009, +0.023], held-out P2 +0.020 [-0.001, +0.042]. No
interval excludes 0. The GRU cell loses nothing in distribution when the memory is removed (R0 at
or above R at P8, P16 and P8/G50) and loses on held-out P2; in both transports the held-out cells
need the memory.

Cost per seed (4 121 216 training tokens, 3000 steps, CPU, 4 threads, up to 8 processes of mixed
arms in parallel, so times are indicative): A 152 717 parameters, 799 s, 5178 tok/s; A0 144 525,
1079 s, 4176 tok/s; R 150 699, 208 s, 20 187 tok/s; R0 142 507, 151 s, 27 460 tok/s.

Probe (one linear probe per feature set, fitted on P1, P2, P4, P8 at G10 pooled; mean of 15 seeds):

| arm | features | P1 | P2 | P4 | P8 | P16 | P8/G50 | held-out P2 | held-out P4 |
|---|---|---|---|---|---|---|---|---|---|
| A | model | 1.000 | 0.952 | 0.833 | 0.642 | 0.381 | 0.570 | 0.314 | 0.116 |
| A | $m$ | 1.000 | 0.629 | 0.371 | 0.257 | 0.188 | 0.243 | 0.140 | 0.107 |
| A | transport | 0.301 | 0.211 | 0.153 | 0.141 | 0.091 | 0.088 | 0.000 | 0.000 |
| A | all | 1.000 | 0.701 | 0.433 | 0.296 | 0.204 | 0.221 | 0.024 | 0.005 |
| R | model | 1.000 | 0.926 | 0.765 | 0.534 | 0.312 | 0.469 | 0.162 | 0.023 |
| R | $m$ | 1.000 | 0.823 | 0.544 | 0.326 | 0.204 | 0.305 | 0.222 | 0.074 |
| R | transport | 0.828 | 0.522 | 0.311 | 0.218 | 0.150 | 0.126 | 0.000 | 0.001 |
| R | all | 1.000 | 0.843 | 0.581 | 0.369 | 0.215 | 0.320 | 0.051 | 0.005 |
| A0 | model | 0.671 | 0.438 | 0.289 | 0.199 | 0.143 | 0.136 | 0.010 | 0.001 |
| A0 | transport | 0.989 | 0.695 | 0.417 | 0.275 | 0.167 | 0.117 | 0.010 | 0.001 |
| R0 | model | 1.000 | 0.934 | 0.783 | 0.560 | 0.323 | 0.541 | 0.037 | 0.011 |
| R0 | transport | 1.000 | 0.746 | 0.470 | 0.308 | 0.223 | 0.301 | 0.017 | 0.004 |

In A0 and R0, $m$ is at chance (0.06) and "all" equals transport. In A, R and R0 the pooled linear
probe is below the model wherever the model is below 1.000 in distribution, so it shows no answer
that the readout leaves unused; it is a weaker reader than the trained decoder there. One exception, held-out: in R the probe on
$m$ is above the model at held-out P2 (0.222 against 0.162) and P4 (0.074 against 0.023). In A0 the
probe on the oscillator state is above the model at P1-P8 (P1 0.989 against 0.671; P8 +0.076, 15 of
15 seeds): the oscillator state holds one stored pair almost fully and the trained readout does
not use it. Even read by the probe, A0 at P8 (0.275) is below the R0 model (0.560). With the
memory on, the oscillator state carries little of the answer (0.301 at P1; GRU cell 0.828).

Reading. Per the rule: A above R and A0 not above R0, so the advantage of the oscillator pipeline
on associative recall is an interaction of the oscillator transport with the memory $m$, not a
property of the oscillators as a carrier. Both tasks now give the same 2 x 2: without $m$ the GRU
cell is the better transport (B3d -0.411, B4 -0.355). Open and not tested here: what in the
oscillator transport makes $m$ more useful than the GRU cell does (the write or the query path),
and whether the A0 deficit is a readout failure (the probe at P1 says partly yes). Limits: one
oscillator configuration (N = 32, fixed $\omega$, calibrated global gain), 3000 steps, linear
probes only, 512 evaluation sequences per cell and seed. Next step is an owner decision.

**Pre-registration: Experiment B5, memory path isolation (2026-12-20; owner: compute window until
10:00 on 2026-12-20, continue without asking; design proposed by the external reviewer).** B4 left
the A - R advantage as an interaction of the oscillator transport with $m$. B5 asks which memory
path carries it. Two hybrid arms hold both transports, each with its own state, normaliser and
pair-feature projection, driven by the same token embedding:

- **W** (`chordnet_osc_write`): the oscillator features $c^{osc}_t$ feed the write path (write
  gate, erase gate, candidate); the GRU-cell features $c^{gru}_t$ feed the read path (read gate)
  and the decoder.
- **Q** (`chordnet_osc_read`): the reverse; $c^{gru}_t$ writes, $c^{osc}_t$ reads and decodes.

The write-path transport reaches the output only through $m$. With A (both paths oscillator) and R
(both GRU cell) from B4 the four arms form a 2 x 2: write transport x read transport. Oscillator
settings as in arm A (`calibrated_global`, `learn_omega=false`, `scale_decay=false`), memory
`full`, `configs/assoc.yaml` unchanged, 3000 steps, seeds 0-14 paired with B4, CPU queue (8
processes, 4 threads), trained weights saved. No hyperparameter is changed after the start. Both
hybrids have the same parameter count (both transports: 245 325, against A 152 717 and R 150 699); this is reported and
does not affect the primary contrast.

- **Primary endpoint:** W - Q accuracy at in-dist P8/G10, paired, 15 seeds, 95% t-interval.
- **Secondary:** main effect of the write transport, ((A + W) - (Q + R)) / 2, and of the read
  transport, ((A + Q) - (W + R)) / 2, and their interaction, at P8/G10; W - R, Q - R, A - W, A - Q;
  the same contrasts at held-out P2/G10 and P4/G10, in-dist P16/G10 and P8/G50; P1/G10 per arm
  (basic learning); cost per arm (tokens, time, tokens per second, parameters).
- **Reading:** W above Q (CI above 0): the oscillators help more on the write path. Q above W: more
  on the read path. CI includes 0: no dominant path. If an arm fails basic learning (P1/G10 below
  0.95 in most seeds), its contrasts are not read as evidence for a path. If both hybrids are at or
  below R while A is above R, the advantage needs the oscillators on both paths. No mechanism is
  added to rescue an arm.

**Result, B5** (`outputs/expB_assoc_b5_{W,Q}_seed*`, queue `outputs/q_b5`, analysis
`outputs/b5_analysis.py`; all 30 runs completed on CPU, none failed; A and R are the B4 runs).
Accuracy, mean of 15 seeds, chance 0.0625:

| arm (write / read) | P1/G10 | P2/G10 | P4/G10 | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|---|---|---|
| A (osc / osc) | 1.000 | 0.949 | 0.840 | 0.623 | 0.374 | 0.578 | 0.312 | 0.120 |
| R (GRU / GRU) | 1.000 | 0.921 | 0.774 | 0.530 | 0.301 | 0.482 | 0.170 | 0.021 |
| W (osc / GRU) | 1.000 | 0.974 | 0.895 | 0.692 | 0.420 | 0.615 | 0.553 | 0.246 |
| Q (GRU / osc) | 1.000 | 0.756 | 0.502 | 0.315 | 0.198 | 0.281 | 0.112 | 0.006 |

All arms pass basic learning (P1/G10 1.000 in every seed). **Primary endpoint: W - Q at in-dist
P8/G10 = +0.377 [+0.351, +0.404], W above Q in 15 of 15 pairs.** Per the rule: the oscillators help
on the write path.

Secondary, paired, 95% t-interval, seeds with a positive difference:

| contrast | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|
| W - Q | +0.377 [+0.351, +0.404] 15/15 | +0.221 [+0.205, +0.237] 15/15 | +0.335 [+0.296, +0.373] 15/15 | +0.441 [+0.384, +0.498] 15/15 | +0.241 [+0.198, +0.283] 15/15 |
| write effect ((A+W)-(Q+R))/2 | +0.235 [+0.218, +0.253] 15/15 | +0.147 [+0.135, +0.160] 15/15 | +0.215 [+0.194, +0.236] 15/15 | +0.292 [+0.254, +0.330] 15/15 | +0.170 [+0.145, +0.195] 15/15 |
| read effect ((A+Q)-(W+R))/2 | -0.142 [-0.158, -0.126] 0/15 | -0.074 [-0.085, -0.062] 0/15 | -0.119 [-0.146, -0.092] 0/15 | -0.149 [-0.192, -0.106] 0/15 | -0.071 [-0.095, -0.047] 1/15 |
| interaction (A-W)-(Q-R) | +0.145 [+0.100, +0.190] 14/15 | +0.057 [+0.031, +0.083] 13/15 | +0.164 [+0.123, +0.205] 14/15 | -0.183 [-0.267, -0.100] 1/15 | -0.111 [-0.155, -0.067] 1/15 |
| W - R | +0.163 [+0.137, +0.188] 15/15 | +0.119 [+0.099, +0.138] 15/15 | +0.133 [+0.103, +0.164] 15/15 | +0.383 [+0.323, +0.444] 15/15 | +0.225 [+0.185, +0.266] 15/15 |
| Q - R | -0.215 [-0.242, -0.188] 0/15 | -0.102 [-0.120, -0.084] 0/15 | -0.201 [-0.239, -0.164] 0/15 | -0.058 [-0.087, -0.028] 2/15 | -0.015 [-0.021, -0.009] 0/15 |
| A - W | -0.070 [-0.098, -0.041] 1/15 | -0.045 [-0.063, -0.028] 1/15 | -0.037 [-0.068, -0.007] 5/15 | -0.241 [-0.320, -0.162] 0/15 | -0.126 [-0.172, -0.080] 1/15 |

Cost per seed (4 121 216 training tokens, CPU, 4 threads, 8 processes in parallel): W 245 325
parameters, 922 s, 4536 tok/s; Q 245 325, 1019 s, 4060 tok/s (A 152 717, 799 s; R 150 699, 208 s).

Reading. The oscillator transport is useful as the writer into $m$ and harmful as the reader: W is
the best arm in every cell (above A and R), Q the worst. The write effect is positive and the read
effect negative in every cell, with all 15 seeds agreeing. A sits between: it gains from the
oscillator write and loses from the oscillator read. Limits and confound: W and Q have 245 325
parameters against about 151 000-153 000 for A and R, and two transports instead of one. Q has the
same count and is the worst arm, so parameter count alone does not explain W - Q; but W - R and
W - A mix the oscillator write with the extra parameters and with the split into separate write
and read transports. One oscillator configuration (N = 32, fixed $\omega$, calibrated global gain),
3000 steps, one task. Not yet tested: a matched control with two transports of the same kind
(GRU / GRU, oscillator / oscillator).

**Pre-registration: Experiment B6, two-transport control (2026-12-20; owner: compute window until
10:00 on 2026-12-20, continue without asking; agreed with the external reviewer).** B6 removes the
structure confound of B5. Two new arms have the same two-transport structure as W and Q, with two
independent transports of one kind (no shared weights or state), the first on the write path, the
second on the read path and the decoder:

- **G2** (`chordnet_gru_gru`): GRU cell writes, a second GRU cell reads. 243 307 parameters.
- **O2** (`chordnet_osc_osc`): oscillator bank writes, a second oscillator bank (own coupling,
  resonance, input projection) reads; oscillator settings as in arm A. About 247 300 parameters.

With W (osc / GRU) and Q (GRU / osc) from B5 the four arms form a 2 x 2, write transport x read
transport, all with two transports and 243 000-247 500 parameters. `configs/assoc.yaml`
unchanged, memory `full`, 3000 steps, seeds 0-14 paired with B4 and B5, CPU queue (8 processes, 4
threads), trained weights saved. No hyperparameter is changed after the start. The code change
leaves W, Q, A and R bit-identical (checked: same logits from the same seed before and after).

- **Primary endpoint:** W - G2 accuracy at in-dist P8/G10, paired, 15 seeds, 95% t-interval
  (oscillator against GRU-cell writer, same GRU-cell reader, same structure).
- **Secondary:** O2 - Q (the same write contrast with an oscillator reader); the write main
  effect ((W + O2) - (G2 + Q)) / 2, the read main effect ((Q + O2) - (W + G2)) / 2 and their
  interaction; G2 - R and O2 - A (effect of the second transport per kind); the same contrasts at
  held-out P2/G10 and P4/G10, in-dist P16/G10 and P8/G50; P1/G10 per arm; cost per arm.
- **Reading:** W above G2 (CI above 0): the oscillator writer is better than the GRU-cell writer at
  matched structure, so the B5 write effect is not explained by the structure. CI includes 0: the
  B5 write advantage may come from the two-transport structure. W below G2: no oscillator write
  advantage. O2 - Q is read the same way for the oscillator reader. If an arm fails basic learning
  (P1/G10 below 0.95 in most seeds), its contrasts are not read as evidence. No mechanism is added
  to rescue an arm.

**Result, B6** (`outputs/expB_assoc_b6_{G2,O2}_seed*`, queue `outputs/q_b6`, analysis
`outputs/b6_analysis.py`; all 30 runs completed on CPU, none failed; W and Q from B5, A and R from
B4). Accuracy, mean of 15 seeds, chance 0.0625:

| arm (write / read) | params | P1/G10 | P2/G10 | P4/G10 | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|---|---|---|---|
| W (osc / GRU) | 245 325 | 1.000 | 0.974 | 0.895 | 0.692 | 0.420 | 0.615 | 0.553 | 0.246 |
| G2 (GRU / GRU) | 243 307 | 1.000 | 0.933 | 0.804 | 0.573 | 0.339 | 0.557 | 0.284 | 0.065 |
| O2 (osc / osc) | 247 343 | 1.000 | 0.929 | 0.796 | 0.562 | 0.328 | 0.535 | 0.243 | 0.064 |
| Q (GRU / osc) | 245 325 | 1.000 | 0.756 | 0.502 | 0.315 | 0.198 | 0.281 | 0.112 | 0.006 |
| A (osc, one transport) | 152 717 | 1.000 | 0.949 | 0.840 | 0.623 | 0.374 | 0.578 | 0.312 | 0.120 |
| R (GRU, one transport) | 150 699 | 1.000 | 0.921 | 0.774 | 0.530 | 0.301 | 0.482 | 0.170 | 0.021 |

All arms pass basic learning (P1/G10 1.000 in every seed). **Primary endpoint: W - G2 at in-dist
P8/G10 = +0.119 [+0.091, +0.146], W above G2 in 15 of 15 pairs.** Per the rule: at matched
structure (two transports, 243 000-247 500 parameters, the same GRU-cell reader) the oscillator
writer is better than the GRU-cell writer; the B5 write effect is not explained by the structure.

Secondary, paired, 95% t-interval, seeds with a positive difference:

| contrast | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|
| W - G2 | +0.119 [+0.091, +0.146] 15/15 | +0.081 [+0.059, +0.102] 15/15 | +0.059 [+0.032, +0.086] 13/15 | +0.269 [+0.203, +0.336] 15/15 | +0.181 [+0.138, +0.224] 15/15 |
| O2 - Q | +0.247 [+0.222, +0.271] 15/15 | +0.129 [+0.110, +0.149] 15/15 | +0.254 [+0.225, +0.283] 15/15 | +0.131 [+0.068, +0.194] 13/15 | +0.058 [+0.041, +0.075] 15/15 |
| write effect ((W+O2)-(G2+Q))/2 | +0.183 [+0.167, +0.199] 15/15 | +0.105 [+0.092, +0.118] 15/15 | +0.156 [+0.133, +0.179] 15/15 | +0.200 [+0.158, +0.242] 15/15 | +0.120 [+0.098, +0.142] 15/15 |
| read effect ((Q+O2)-(W+G2))/2 | -0.195 [-0.214, -0.176] 0/15 | -0.116 [-0.130, -0.102] 0/15 | -0.178 [-0.206, -0.150] 0/15 | -0.241 [-0.286, -0.196] 0/15 | -0.121 [-0.149, -0.093] 0/15 |
| interaction (W-G2)-(O2-Q) | -0.128 [-0.169, -0.087] 1/15 | -0.049 [-0.082, -0.016] 2/15 | -0.195 [-0.228, -0.163] 0/15 | +0.138 [+0.039, +0.237] 11/15 | +0.123 [+0.074, +0.172] 14/15 |
| G2 - R | +0.044 [+0.020, +0.068] 13/15 | +0.038 [+0.019, +0.058] 13/15 | +0.074 [+0.047, +0.102] 13/15 | +0.114 [+0.074, +0.154] 13/15 | +0.044 [+0.027, +0.061] 14/15 |
| O2 - A | -0.061 [-0.085, -0.037] 0/15 | -0.046 [-0.067, -0.026] 1/15 | -0.043 [-0.076, -0.010] 4/15 | -0.069 [-0.148, +0.010] 5/15 | -0.056 [-0.080, -0.032] 2/15 |
| W - A | +0.070 [+0.041, +0.098] 14/15 | +0.045 [+0.028, +0.063] 14/15 | +0.037 [+0.007, +0.068] 10/15 | +0.241 [+0.162, +0.320] 15/15 | +0.126 [+0.080, +0.172] 14/15 |
| O2 - G2 | -0.012 [-0.035, +0.011] 5/15 | -0.011 [-0.032, +0.010] 6/15 | -0.022 [-0.056, +0.012] 7/15 | -0.041 [-0.106, +0.025] 5/15 | -0.001 [-0.027, +0.025] 7/15 |

Cost per seed (4 121 216 training tokens, CPU, 4 threads, 8 processes in parallel): G2 341 s,
12 580 tok/s; O2 1600 s, 2584 tok/s (W 922 s, Q 1019 s).

Reading. With the structure matched, the write effect stays positive (+0.183 at P8/G10) and the
read effect negative (-0.195) in every cell and every seed: the oscillator transport is the better
writer into $m$ and the worse reader, whatever the other path uses. The second transport by
itself helps the GRU cell a little (G2 - R +0.044) and hurts the oscillators (O2 - A -0.061); O2
and G2 do not differ (CI includes 0 in every cell): an oscillator writer with an oscillator reader
is as good as two GRU cells. W is the best arm; it beats A by +0.070 in distribution and +0.241 at
held-out P2. This is the first result in the programme where the oscillator transport has a
specific measured advantage over the GRU-cell control at matched structure, and it is confined to
one role: producing the features from which $m$ is written. Limits: one task (associative recall,
Experiment B), one oscillator configuration (N = 32, fixed $\omega$, calibrated global gain), 3000
steps, a single GRU-cell control rather than a tuned GRU baseline; the oscillator writer is 3.8x
slower per token than G2 on CPU. What in the oscillator write path carries the effect (pair
features, coupling, the dynamics itself) is not yet tested.

**Pre-registration: Experiments B7 and B8, what in the oscillator writer carries the effect
(2026-12-20; owner: compute window until 10:00 on 2026-12-20, continue without asking; order
proposed by the external reviewer).** Both change one setting of arm W (oscillator writer, GRU-cell
reader); in W the oscillators are only on the write path, so the change touches only the writer.
Run in one CPU queue (8 processes, 4 threads), 3000 steps, seeds 0-14 paired with B4-B6,
`configs/assoc.yaml` unchanged, trained weights saved; W and G2 are the B5 and B6 runs. No
hyperparameter is changed after the start.

- **B7, arm WK0:** W with `oscillator.kappa=0`: the coupling force $-\kappa L x$ is removed;
  frequencies, damping, input scaling, pair features, memory and reader are unchanged (the
  coupling and resonance modules stay but have no effect).
  - **Primary endpoint:** WK0 - G2 at in-dist P8/G10, paired, 15 seeds, 95% t-interval.
  - **Key secondary:** W - WK0 at P8/G10; both contrasts also at held-out P2/G10 and P4/G10,
    in-dist P16/G10 and P8/G50.
  - **Reading:** WK0 above G2 (CI above 0): the oscillator writer keeps an advantage without
    coupling. WK0 at G2 while W above G2: coupling is a candidate mechanism. W - WK0 is read as
    "no measurable contribution of coupling" only if its 95% CI lies inside [-0.03, +0.03];
    a CI that merely includes 0 but is wider is reported as inconclusive.
- **B8, arm WW:** W with `oscillator.learn_omega=true` (frequencies learned instead of fixed).
  - **Primary endpoint:** WW - W at in-dist P8/G10, paired, 15 seeds, 95% t-interval.
  - **Secondary:** WW - G2; the same cells as B7.
  - **Reading:** CI above 0: learning $\omega$ helps the writer; below 0: it hurts; inside
    [-0.03, +0.03]: no practical difference; otherwise inconclusive.

In both, an arm that fails basic learning (P1/G10 below 0.95 in most seeds) is not read as
evidence. No mechanism is added to rescue an arm.

**Result, B7 and B8** (`outputs/expB_assoc_b78_{WK0,WW}_seed*`, queue `outputs/q_b78`, analysis
`outputs/b78_analysis.py`; all 30 runs completed on CPU, none failed; W from B5, G2 from B6).
Accuracy, mean of 15 seeds, chance 0.0625:

| arm | P1/G10 | P2/G10 | P4/G10 | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|---|---|---|
| W | 1.000 | 0.974 | 0.895 | 0.692 | 0.420 | 0.615 | 0.553 | 0.246 |
| WK0 (W, $\kappa = 0$) | 1.000 | 0.973 | 0.892 | 0.690 | 0.422 | 0.618 | 0.518 | 0.234 |
| WW (W, learned $\omega$) | 1.000 | 0.972 | 0.885 | 0.677 | 0.418 | 0.619 | 0.511 | 0.223 |
| G2 | 1.000 | 0.933 | 0.804 | 0.573 | 0.339 | 0.557 | 0.284 | 0.065 |

All arms pass basic learning. Paired, 95% t-interval, seeds with a positive difference:

| contrast | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|
| **WK0 - G2 (B7 primary)** | **+0.116 [+0.087, +0.145] 14/15** | +0.083 [+0.058, +0.107] 14/15 | +0.062 [+0.035, +0.089] 14/15 | +0.234 [+0.133, +0.335] 13/15 | +0.169 [+0.109, +0.229] 15/15 |
| W - WK0 | +0.003 [-0.016, +0.022] 9/15 | -0.002 [-0.018, +0.014] 5/15 | -0.003 [-0.025, +0.019] 5/15 | +0.035 [-0.081, +0.152] 7/15 | +0.012 [-0.062, +0.086] 7/15 |
| **WW - W (B8 primary)** | **-0.015 [-0.040, +0.011] 8/15** | -0.002 [-0.023, +0.020] 6/15 | +0.004 [-0.021, +0.028] 9/15 | -0.042 [-0.140, +0.056] 8/15 | -0.024 [-0.095, +0.048] 5/15 |
| WW - G2 | +0.104 [+0.078, +0.130] 15/15 | +0.079 [+0.059, +0.098] 15/15 | +0.062 [+0.042, +0.082] 15/15 | +0.227 [+0.144, +0.311] 13/15 | +0.157 [+0.095, +0.220] 14/15 |

Cost per seed (CPU, 8 processes of 4 threads): WK0 600 s, 6899 tok/s; WW 978 s, 4254 tok/s (W
922 s, G2 341 s).

Reading, B7. WK0 is above G2 (primary): the oscillator writer keeps its advantage without the
coupling force. W - WK0 lies inside [-0.03, +0.03] at P8/G10, P16/G10 and P8/G50: in distribution
the coupling and resonance contribute nothing measurable to the writer. At held-out P2 and P4 the
intervals are wider than the margin and the contrast is inconclusive there. The advantage comes
from the uncoupled oscillator dynamics (driven damped oscillators with fixed frequencies, their
input mapping and pair features), not from resonant routing; without coupling the writer is also
35% faster. Reading, B8. WW - W is not above 0 and its interval [-0.040, +0.011] is not inside
the margin: inconclusive, with no sign that learning $\omega$ helps the writer; WW stays above G2
in every cell.

**Pre-registration: Experiment B9, oscillator writer on temporal XOR (2026-12-20; owner: compute
window until 10:00 on 2026-12-20, continue without asking; third in the reviewer's order, run
after B7/B8 in the same window).** Generality check of the B6 result on the second task. Arms W
(oscillator writer, GRU-cell reader; oscillator settings as arm A) and G2 (two GRU cells), the
B6 models unchanged, on the B3c protocol: `configs/xor_curriculum.yaml` (gap curriculum 8 / 16 /
32), 3000 steps, batch 64, seeds 0-14 paired, all runs on CPU (queue of 8 processes with 4
threads, started when the B7/B8 queue is empty), evaluation and checkpoints as B3c. Analysis
`outputs/b3c_analysis.py b9 W G2`.

- **Validity:** both arms must have mean accuracy $\ge 0.95$ at $g = 32$; otherwise the
  comparison beyond it is reported but not interpreted.
- **Primary endpoint:** W - G2 accuracy at equal $g = 128$, all 15 pairs (as B3c).
- **Secondary:** learned seeds per arm; W - G2 at $g = 64, 96, 192, 256$ and the mean of the
  triples; comparison with A and R of B3c (same data, one transport each) reported descriptively.
- **Reading:** CI above 0: the oscillator-writer advantage carries over to temporal XOR. CI
  includes 0: no evidence that it does. CI below 0: G2 is better on this task. If W does not win,
  no other task is chosen to find a win.

**Result, B9** (`outputs/expB2_xor_b9_{W,G2}_seed*`, queue `outputs/q_b9`, analysis
`outputs/b9_analysis.txt`; all 30 runs completed on CPU, none failed). Validity holds: all 15
seeds learn in both arms ($g = 32$: W 1.000, G2 1.000). Mean accuracy, with A and R of B3c
(same data, one transport each) for reference:

| $g$ | 32 | 64 | 96 | 128 | 192 | 256 | triples |
|---|---|---|---|---|---|---|---|
| W (osc writer, GRU reader) | 1.000 | 0.962 | 0.784 | 0.688 | 0.622 | 0.620 | 1.000 / 0.997 / 0.997 |
| G2 (two GRU cells) | 1.000 | 0.908 | 0.751 | 0.689 | 0.620 | 0.577 | 1.000 / 0.983 / 0.988 |
| A of B3c (osc) | 1.000 | 0.925 | 0.705 | 0.531 | 0.474 | 0.452 | 1.000 / 1.000 / 1.000 |
| R of B3c (GRU cell) | 1.000 | 0.856 | 0.750 | 0.709 | 0.648 | 0.584 | 1.000 / 0.947 / 0.957 |

**Primary endpoint: W - G2 at $g = 128$ = -0.001 [-0.184, +0.182], W above G2 in 8 of 15
pairs.** Per the rule: CI includes 0, no evidence that the oscillator-writer advantage carries
over to temporal XOR. Secondary, W - G2: $g = 64$ +0.054 [-0.034, +0.141] (7/15); $g = 96$ +0.033
[-0.117, +0.183] (8/15); $g = 192$ +0.002 [-0.148, +0.153] (6/15); $g = 256$ +0.043 [-0.092,
+0.179] (7/15); mean of the triples +0.008 [-0.009, +0.024] (6/15). Per seed at $g = 128$ both
arms are spread from chance to 1.000 (W 0.44-1.00, G2 0.48-1.00), which makes the intervals wide.
At steps 500 / 1000, $g = 32$: W 0.766 / 0.963, G2 0.691 / 0.905. Cost per seed (8 082 112
training tokens, CPU, 8 processes of 4 threads): W 239 342 parameters, 1987 s, 4057 tok/s; G2
237 324, 688 s, 11 974 tok/s.

Reading. On temporal XOR the two arms do not differ measurably at any length; the task as run
cannot separate them (seed spread of about 0.5 at $g \ge 96$). Descriptively, both
two-transport arms with a GRU-cell reader extrapolate about as well as R of B3c and better than A
of B3c at $g \ge 128$, in line with the B5/B6 finding that the oscillator transport is a weak
reader; this comparison is across experiments and not tested. The B6 writer advantage is so far
shown on associative recall only.

**Pre-registration: Experiment B10, pair features of the oscillator writer (2026-12-20; owner:
compute window until 10:00 on 2026-12-20, continue without asking; proposed by the external
reviewer after B7/B8, run after B9).** Arm **WKA**: WK0 (oscillator writer without coupling, GRU-cell
reader) with `pair_features.writer_features=amplitude`: the write-path pair features keep the
amplitude terms $A_{ij} = \hat x_i \hat x_j$ and drop the phase terms
$P_{ij} = \hat x_i \hat v_j - \hat x_j \hat v_i$; the reader's pair features stay `full`
(new config field, used only by the two-transport models; every existing arm is bit-identical,
checked on logits). 213 581 parameters (WK0 245 325; the difference is the smaller writer
projection). Experiment B, `configs/assoc.yaml`, 3000 steps, seeds 0-14 paired with WK0 and G2,
CPU queue of 8 processes with 4 threads, started when the B9 queue is empty. The reviewer proposed
5 seeds as a screen; 15 fit in the window and are used.

- **Primary endpoint:** WKA - WK0 at in-dist P8/G10, paired, 15 seeds, 95% t-interval.
- **Secondary:** WKA - G2; both at P16/G10, P8/G50, held-out P2/G10 and P4/G10.
- **Reading:** CI below 0: the phase terms carry part of the writer advantage. CI inside
  [-0.03, +0.03]: amplitude terms suffice in distribution. Otherwise inconclusive. WKA above G2
  says whether the advantage survives without phase terms. Fewer parameters in WKA are reported;
  they cannot explain a gain of WKA, only possibly a loss.

**Result, B10** (`outputs/expB_assoc_b10_WKA_seed*`, queue `outputs/q_b10`, analysis
`outputs/b10_analysis.py`; all 15 runs completed on CPU, none failed; WK0 from B7, G2 from B6).
Accuracy, mean of 15 seeds:

| arm | P1/G10 | P2/G10 | P4/G10 | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|---|---|---|
| WK0 (writer full pair features) | 1.000 | 0.973 | 0.892 | 0.690 | 0.422 | 0.618 | 0.518 | 0.234 |
| WKA (writer amplitude only) | 1.000 | 0.964 | 0.874 | 0.655 | 0.389 | 0.598 | 0.537 | 0.220 |
| G2 | 1.000 | 0.933 | 0.804 | 0.573 | 0.339 | 0.557 | 0.284 | 0.065 |

**Primary endpoint: WKA - WK0 at in-dist P8/G10 = -0.035 [-0.063, -0.007], WKA above WK0 in 4 of
15 pairs.** Per the rule: the phase terms carry part of the writer advantage. Secondary, WKA - WK0:
P16/G10 -0.033 [-0.053, -0.012] (3/15); P8/G50 -0.020 [-0.039, -0.002] (3/15); held-out P2
+0.018 [-0.104, +0.141] (7/15), P4 -0.014 [-0.101, +0.074] (6/15), inconclusive. WKA - G2: P8/G10
+0.081 [+0.054, +0.109] (15/15); P16/G10 +0.050 [+0.030, +0.070]; P8/G50 +0.041 [+0.009, +0.073];
held-out P2 +0.253 [+0.156, +0.349], P4 +0.155 [+0.079, +0.231]. Cost: WKA 213 581 parameters, 529
s per seed, 7827 tok/s.

Reading. Without the phase terms the oscillator writer keeps most of its advantage over the two
GRU cells (+0.081 of the +0.116 of WK0 at P8/G10, about 70%) and loses the rest in distribution;
held out the two writers do not differ measurably. WKA has 31 744 fewer parameters than WK0, so
part of the loss could also come from the smaller writer projection; the remaining advantage over
G2 (which has more parameters) cannot.

**Summary of the 2026-12-20 night (B5-B10, associative recall unless stated).** (1) The advantage
of the oscillator pipeline over the GRU-cell control (A - R, B4) comes from the memory write path:
the oscillator transport is the better writer into $m$ and the worse reader (B5), also at matched
two-transport structure (B6: W - G2 +0.119, 15/15; write effect +0.183, read effect -0.195, every
cell and seed). (2) The writer advantage needs neither coupling nor resonance (B7: W - WK0 inside
+/-0.03 in distribution) nor learned frequencies (B8: no gain, inconclusive). (3) About 70% of it
survives with amplitude-only pair features; the phase terms carry the rest (B10). (4) On temporal
XOR the oscillator writer does not differ from two GRU cells (B9, wide intervals): the advantage is
shown on one task only. (5) Cost: the oscillator writer is 1.8-2.9x slower per token than G2 on CPU
(WK0 600 s, WKA 529 s, W 922 s, G2 341 s per seed). Not shown: an advantage over a tuned GRU or
Transformer, on language modelling, or on a second task. Proposed next (owner decision): a
representation study of the uncoupled oscillator writer (what in $\hat x$, $\hat v$ makes $m$
easier to write), and a second task with enough discriminative power (low seed variance).

The external reviewer's critical analysis of B5-B10 is kept as
`docs/ChordNet_B5-B10_Critical_Analysis_v1.0.md` (received 2026-12-20; its order for the next
phase: B10 parameter confound, then representation probes, then a second task). Its terminology is
adopted: the $A_{ij}$ arm (WKA) is "displacement-product-only", not a claim about oscillator amplitude.

**Pre-registration: Experiment B11, the B10 parameter confound (2026-12-20; owner: go on the
reviewer's next-phase plan, given after the B5-B10 analysis).** B10 removed the phase terms and
31 744 writer-projection parameters at once. Two new arms have exactly the writer projection size
of WKA (213 580 parameters each counted on `configs/assoc.yaml`, equal to WKA; WK0 245 324):
**WKH**, WK0 with `pair_features.writer_features=full_half`: both $A_{ij}$ and $P_{ij}$, on every
other pair $i<j$ of the upper-triangular order (248 pairs; new pair-feature mode, all existing modes
and arms unchanged); and **WKP**, WK0 with `writer_features=phase`: $P_{ij}$ on all pairs, no
$A_{ij}$. Reader pair features stay `full`; same memory, training, 3000 steps, seeds 0-14 paired
with WKA (B10), WK0 (B7) and G2 (B6); CPU queue of 8 processes with 4 threads.

- **Primary endpoint:** WKH - WKA at in-dist P8/G10, paired, 15 seeds, 95% t-interval
  (phase-sensitive against displacement-product-only at equal projection size and parameters).
- **Secondary:** WKP - WKA, WKH - WK0, WKP - WK0, WKH - G2, WKP - G2; all at P16/G10, P8/G50,
  held-out P2/G10 and P4/G10.
- **Reading:** WKH - WKA CI above 0: the phase terms add to the writer at matched size; the B10 loss
  is not (only) capacity. CI inside [-0.03, +0.03]: at matched size the phase terms add nothing
  measurable and the B10 loss is attributed to the smaller projection. Otherwise inconclusive.
  WKH - WK0 inside +/-0.03 says half the pairs suffice; WKP - WKA compares the two kinds of pair term
  alone at equal size.

**Result, B11** (`outputs/expB_assoc_b11_{WKH,WKP}_seed*`, queue `outputs/q_b11`, analysis
`outputs/b11_analysis.py`; all 30 runs completed on CPU, none failed; WKA from B10, WK0 from B7, G2
from B6). Accuracy, mean of 15 seeds:

| arm | writer pair features | params | P2/G10 | P4/G10 | P8/G10 | P16/G10 | P8/G50 | held-out P2/G10 | held-out P4/G10 |
|---|---|---|---|---|---|---|---|---|---|
| WK0 | A and P, all pairs | 245 325 | 0.973 | 0.892 | 0.690 | 0.422 | 0.618 | 0.518 | 0.234 |
| WKH | A and P, every other pair | 213 581 | 0.977 | 0.904 | 0.705 | 0.425 | 0.629 | 0.609 | 0.290 |
| WKP | P only | 213 581 | 0.979 | 0.902 | 0.700 | 0.416 | 0.622 | 0.573 | 0.271 |
| WKA | A only | 213 581 | 0.964 | 0.874 | 0.655 | 0.389 | 0.598 | 0.537 | 0.220 |
| G2 | (GRU writer) | 243 307 | 0.933 | 0.804 | 0.573 | 0.339 | 0.557 | 0.284 | 0.065 |

(P1/G10 is 1.000 for every arm and seed.)

**Primary endpoint: WKH - WKA at in-dist P8/G10 = +0.050 [+0.019, +0.082], WKH above WKA in 13 of
15 pairs.** Per the rule: at equal projection size and parameter count the phase terms add to the
writer; the B10 loss is not a capacity effect. Secondary at P8/G10: WKP - WKA +0.045 [+0.013,
+0.077] (11/15); WKH - WK0 +0.016 [-0.007, +0.038] (8/15 above); WKP - WK0 +0.011 [-0.013, +0.034];
WKH - G2 +0.132 [+0.110, +0.153] (15/15); WKP - G2 +0.127 [+0.101, +0.152] (15/15). WKH - WKA at
P16/G10 +0.036 [+0.018, +0.054], P8/G50 +0.031 [+0.004, +0.058]; WKP - WKA P16 +0.027 [+0.000,
+0.054], P8/G50 +0.024 [-0.009, +0.058]. Held out all WKH/WKP - WKA/WK0 intervals include 0 (point
estimates +0.04 to +0.09); against G2 +0.21 to +0.33, 15/15. Cost: 903 s (WKH) and 908 s (WKP) per
seed, 4673 and 4770 tok/s.

Reading. With the projection size held fixed, writers that see the phase terms $P_{ij}$ (WKH with
half the pairs, WKP with $P$ alone) beat the displacement-product-only writer (WKA) by about 0.05 at
P8/G10, and $P$ alone does about as well as $A$ and $P$ together; the B10 loss came from dropping
$P$, not from the smaller projection. Half the pairs do not lose measurably against all pairs (WKH -
WK0 +0.016), but the interval exceeds the +0.03 margin on the upper side, so equivalence is not
shown; non-inferiority beyond -0.03 holds for WKH and WKP. The per-seed train time of WKH and WKP
is higher than WKA's (903 against 529 s) at the same parameter count; not investigated.

**Pre-registration: Experiment B12, linear probes on the memory write path (2026-12-20; owner: go
on the reviewer's next-phase plan, its priority 2; no training).** Script
`experiments/probe_writer.py` on the existing checkpoints of W (B5), G2 (B6), WK0 (B7), WKA (B10)
and, once B11 is done, WKH and WKP; seeds 0-14. Per checkpoint: in-dist sequences with P=8, G=10;
probe-train 4096 and probe-test 2048 sequences from separate generators (seeds disjoint from
training and from the stored evaluation). Recorded per token on the write path: the writer's
normalized state $[\hat x;\hat v]$ (for G2 the first GRU cell's), its projection $c_{write}$, and
$m$ after the token's write. Probes are standardized multinomial logistic regressions (L-BFGS, 200
iterations, L2 1e-4):

- **bind** (at the value token and at the SEP of every pair): the pair identity key x value (256
  classes): is the conjunction linearly present at the write input?
- **recall** (at the last gap token, query not yet seen): for each key $j$, the value stored under
  $j$, on sequences that contain $j$, averaged over the 16 keys (chance 1/16): is the stored
  association linearly decodable from $m$ (and from the writer's state)?
- **Check:** the model's own accuracy on the stored evaluation batches reproduces `final_eval`
  in-dist P8/G10 (bf16 kernels; tolerance 0.01).

- **Primary endpoint:** recall from $m$, WK0 - G2, paired, 15 seeds, 95% t-interval.
- **Secondary:** recall from $m$, W - G2 and WKA - WK0 (and WKH, WKP against WKA); bind at SEP
  from $c_{write}$ and from $m$ for the same pairs; per arm, the across-seed correlation of recall
  from $m$ with the model's accuracy (descriptive).
- **Reading:** primary CI above 0: the oscillator writer leaves more linearly decodable key-value
  content in $m$; the writer advantage is (at least partly) what is stored. CI inside
  [-0.03, +0.03]: $m$ holds equally decodable content and the advantage lies in how usable it is
  to the GRU reader (format, not amount). CI below 0: G2 stores more, yet reads it worse.
  Probe accuracy shows information present to a linear map; it does not show that the model uses it.

**Result, B12** (`outputs/b12_probes/*.jsonl`, launcher `outputs/b12_chain.cmd`, analysis
`outputs/b12_analysis.py`; 90 checkpoints, 6 arms x 15 seeds, no failure). Probe test accuracy, mean
of 15 seeds (bind chance 1/256, recall chance 1/16 = 0.0625):

| arm | model acc | bind@value $c_{write}$ | bind@SEP $c_{write}$ | bind@SEP $m$ | recall $[\hat x;\hat v]$ | recall $c_{write}$ | recall $m$ | corr(recall $m$, acc) |
|---|---|---|---|---|---|---|---|---|
| W | 0.690 | 0.988 | 0.973 | 0.457 | 0.095 | 0.081 | 0.511 | +0.63 |
| WK0 | 0.691 | 0.990 | 0.970 | 0.439 | 0.094 | 0.080 | 0.508 | +0.73 |
| WKH | 0.701 | 0.986 | 0.971 | 0.441 | 0.094 | 0.081 | 0.518 | +0.48 |
| WKP | 0.698 | 0.987 | 0.966 | 0.451 | 0.091 | 0.080 | 0.514 | +0.65 |
| WKA | 0.653 | 0.990 | 0.970 | 0.438 | 0.096 | 0.083 | 0.478 | +0.74 |
| G2 | 0.572 | 0.812 | 0.808 | 0.175 | 0.097 | 0.083 | 0.246 | +0.17 |

The writer's state $[\hat x;\hat v]$ holds the pair identity almost perfectly in every arm (bind
0.996-1.000).

Check: the model's own accuracy on the stored evaluation batches deviates from `final_eval` by at
most 0.010 (G2) to 0.022 (WKH) per seed, above the pre-registered tolerance of 0.01 in five arms;
the arm means agree within 0.004. Read as bf16 kernel differences at another thread count (512
sequences per cell, 0.02 = 11 sequences); the checkpoints load correctly, but the check as
registered is not met.

**Primary endpoint: recall from $m$, WK0 - G2 = +0.263 [+0.229, +0.296], 15/15.** Per the rule: the
oscillator writer leaves more linearly decodable key-value content in $m$; the writer advantage is
(at least partly) what is stored. Secondary: W - G2 recall $m$ +0.265 [+0.233, +0.296] (15/15);
bind@SEP $c_{write}$ WK0 - G2 +0.163 [+0.133, +0.192], bind@value +0.178 [+0.149, +0.207], bind@SEP
$m$ +0.264 [+0.230, +0.298] (all 15/15). WKA - WK0: recall $m$ -0.031 [-0.073, +0.012], bind
$c_{write}$ and $m$ within +/-0.01 (model accuracy -0.039 [-0.066, -0.011]). WKH - WKA recall $m$
+0.040 [-0.004, +0.085]; WKP - WKA +0.036 [+0.002, +0.071]. Recall from the writer's state or
$c_{write}$ is near chance in every arm (0.08-0.10): the past pairs are held in $m$, not in the
transport.

Reading. The oscillator writer differs from the GRU writer at the memory input: its projection
$c_{write}$ carries the key-value conjunction linearly (0.97-0.99 against 0.81 for G2, although both
writers' states carry it at 0.996-1.000), and $m$ ends up with about twice the linearly decodable
stored associations (0.51 against 0.25). Within the oscillator arms the phase terms do not change
the conjunction code at $c_{write}$; their effect on recall from $m$ (+0.03 to +0.04) is smaller
and only for WKP - WKA did its interval exclude 0 in the first run (not after the audit, below). Across seeds recall from $m$ tracks the model's
accuracy in the oscillator arms (r +0.48 to +0.74), weakly in G2 (+0.17). Not shown: that the model
reads $m$ through the same linear directions, or why the GRU writer's projection loses the
conjunction that its state holds.

**B12 audit (2026-12-20, no training).** The failed accuracy check had a cause in the loader, not in
bf16 or thread counts: the oscillator's `calibrated_scale` is a non-persistent buffer computed at
construction from the random initial $\zeta_0$, so it is not in the checkpoint, and the first run
rebuilt the models without the training seed (the same checkpoint gave a different accuracy on every
run). `experiments/probe_writer.py` now rebuilds as `assoc_recall.run_one` does (commit 83c5313);
evaluation is then identical across runs and thread counts. Rerun of all 90 checkpoints (first run
kept in `outputs/b12_probes_v1`, `outputs/b12_analysis_v1.txt`): the check passes, max per-seed
deviation 0.0059-0.0098 per arm (G2, which has no oscillator, unchanged at 0.0098). Probe numbers
move by at most 0.006 and no reading changes, with one exception. Primary: recall from $m$, WK0 - G2
= +0.262 [+0.229, +0.296], 15/15 (first run +0.263). Secondary: W - G2 +0.264; bind@SEP $c_{write}$
WK0 - G2 +0.168 [+0.139, +0.197]; WKA - WK0 recall $m$ -0.030 [-0.073, +0.013]; WKH - WKA +0.041
[-0.004, +0.086]; WKP - WKA +0.035 [-0.001, +0.071], now including 0, so no phase contrast on recall
from $m$ excludes 0. The B12 table above is from the first run; the corrected run agrees with it to
0.006. Other checkpoint loaders must rebuild the same way.

The external reviewer's analysis of B12 is kept as `docs/ChordNet_B12_Analysis_and_Next_Steps_v1.0.md`
(received 2026-12-20). Its order: first a reproducibility audit of B12 without training (checkpoint
hashes, dtype, threads, determinism; the accuracy check must close or the result is reported as a
sensitivity analysis), then, with the owner's approval, a parameter-controlled test that separates
the transport state from its projection into $c_{write}$.

**B12 follow-up diagnostic (2026-12-20, no training; `experiments/diag_projection.py`,
`outputs/b13_diag/`).** Before designing the training test the implementation of $c_{write}$ was
checked in both arms. G2's writer already has the same map as the oscillator writer: the same
`PairFeatures` (products $A$, $P$) and the same 1056 -> 64 projection $W$. A GRU writer "with explicit
bilinear binding" would therefore repeat G2 and was not run. Bind@SEP probe (key x value, 256
classes, P8/G10, mean of 15 seeds) on three sites: the state $[\hat x;\hat v]$, the unprojected
features $[\hat x,\hat v,A,P]$ that $W$ receives, and $c_{write} = W[\ldots]$:

| arm | state | features before $W$ | $c_{write}$ | effective rank state / features / $c_{write}$ |
|---|---|---|---|---|
| WK0 | 1.000 | 1.000 | 0.976 | 11.0 / 14.7 / 10.5 |
| W | 0.999 | 1.000 | 0.977 | 11.2 / 14.6 / 10.1 |
| G2 | 0.996 | 1.000 | 0.808 | 12.9 / 18.0 / 11.4 |

The conjunction is lost in the learned projection $W$, not in the state or the products: with an
identical architecture, G2's $W$ does not keep what its input holds.

**Pre-registration: Experiment B13, the G2 write projection (2026-12-20; owner: go for both options,
night window to 07:00).** Question: is G2's loss of the conjunction in $W$ a property of what the
GRU writer's features make $W$ learn, and does closing it close the recall gap to the oscillator
writer? Two new arms, each a change of G2 (B6) only on the write path; reader, memory, data,
training and evaluation unchanged; seeds 0-14, CPU queue `outputs/q_b13`, `configs/assoc.yaml`:
- **G2N:** writer without pair products (`pair_features.writer_features=none`): $c_{write}$ is a
  linear projection of $[\hat x;\hat v]$, where the conjunction is linearly readable (0.996).
  Parameter count 179 819 vs G2 243 307 (the 1056 -> 64 projection becomes 128 -> 64); fewer
  parameters, so a G2N gain cannot come from capacity.
- **G2B:** G2 with an auxiliary pair-identity loss on $c_{write}$: a linear head (not part of the
  model, not in the checkpoint) reads $c_{write}$ at the SEP of every stored pair and predicts
  key x num_values + value; weight 0.1, fixed in advance (`assoc_recall.py --aux-bind 0.1`).
  Model parameters as G2.

Endpoints (B12 probe protocol unchanged, `experiments/probe_writer.py`; G2 and WK0 from the
corrected B12 run): **primary**, recall probe from $m$, paired over seeds, G2N - G2 and G2B - G2.
Secondary: bind@SEP $c_{write}$; model accuracy P8/G10 in distribution and held-out P2; each arm -
WK0 (gap left to the oscillator writer); the diagnostic above on the new arms. 95% paired
t-intervals, 15 seeds.
- **Reading:** an arm's primary interval above 0 means G2's write path was limited by its
  projection, and that arm narrows the gap. If an arm also lies within ±0.03 of WK0 on recall from
  $m$, the oscillator writer's advantage on this task is reproduced without oscillators. If the
  interval includes 0, that change does not help, and the B12 bind gap at $c_{write}$ is not the
  cause of the recall gap. G2B tests the training signal, G2N the input of $W$; they are read
  separately, not pooled.

**Result, B13** (`outputs/expB_assoc_b13_*`, queue `outputs/q_b13`, probes `outputs/b13_probes`,
analysis `outputs/b13_analysis.py`, `outputs/b13_analysis.txt`; 30 runs, none failed; accuracy
check max deviation 0.0059 (G2N), 0.0078 (G2B)). Means, P8/G10:

| arm | model acc | held-out P2 | bind@SEP $c_{write}$ | recall from $m$ | train s/seed |
|---|---|---|---|---|---|
| G2 | 0.572 | 0.284 | 0.808 | 0.246 | 341 |
| G2N | 0.603 | 0.300 | 0.751 | 0.262 | 323 |
| G2B | 0.649 | 0.443 | 1.000 | 0.473 | 501 |
| WK0 | 0.689 | 0.518 | 0.976 | 0.508 | 600 |

Primary: **G2B - G2 recall from $m$ +0.227 [+0.194, +0.259], 15/15**; G2N - G2 +0.016 [+0.003,
+0.029], 13/15. Secondary: G2B - G2 model acc +0.077 [+0.044, +0.110], held-out P2 +0.160 [+0.048,
+0.271]; G2N - G2 model acc +0.031 [+0.008, +0.053], held-out P2 +0.016 [-0.052, +0.084], bind
$c_{write}$ -0.057. Gap to the oscillator writer: G2B - WK0 recall $m$ -0.036 [-0.082, +0.011]
(includes 0, not inside ±0.03, so equivalence is not shown), model acc -0.040 [-0.071, -0.009],
held-out P2 -0.075 [-0.211, +0.061]; G2N - WK0 recall $m$ -0.246, 0/15.

Reading (pre-registered rules): both primary intervals lie above 0, but G2N's effect is small
(+0.016) and its bind at $c_{write}$ falls; removing the products does not fix the projection.
A training signal that makes $W$ keep the pair identity (G2B) recovers about 87% of the WK0 - G2
recall gap (0.227 of 0.262) and about 66% of the accuracy gap, at the same model size. So most of
the oscillator writer's advantage on this task can be reproduced without oscillators, by telling
the GRU writer's projection to keep the key x value conjunction; the oscillator writer gets this
from the task loss alone. The remaining gap (accuracy -0.040, CI below 0) is not explained.
Caveat: G2B adds supervision that WK0 does not get; the comparison shows what the oscillator
writer supplies, not that the two are equivalent mechanisms.

**Pre-registration: Experiment B14, position and dose of the auxiliary loss (2026-12-21; design by
the external reviewer after B13, `ChordNet_G2B_VALUE_Preregistration_v1.0` in the review chat;
owner: night window to 07:00, run the reviewer's suggestions).** B13 outcome B: only G2B helps.
Question: does G2B's effect need the SEP position, or does supervising the pair identity anywhere
in the pair do the same? Arms, each G2B changed in one factor; seeds 0-14, queue `outputs/q_b14`:
- **G2V:** auxiliary loss on $c_{write}$ at the value token $3p+1$ instead of SEP $3p+2$; same
  256-class target, same linear head, weight 0.1, one supervised example per pair as in G2B
  (`--aux-bind 0.1 --aux-bind-pos value`). Causal: at $3p+1$ the writer has seen key and value.
- **G2V3:** G2V at weight 0.03 (first dose signal).
Endpoints (B12 probe protocol): **primary** G2V - G2B, recall probe from $m$, paired over seeds.
Decision: CI inside ±0.03 -> position equivalent; CI entirely below -0.03 -> SEP better; entirely
above +0.03 -> value position better; otherwise inconclusive. Secondary: G2V3 - G2V (same rule),
bind@SEP $c_{write}$, model accuracy P8/G10, held-out P2, each arm - WK0.

**Result, B14** (`outputs/expB_assoc_b14_*`, queue `outputs/q_b14`, probes `outputs/b14_probes`,
analysis `outputs/b14_analysis.txt`; 30 runs, none failed; accuracy check max deviation 0.0078).
Means, P8/G10 (model acc / held-out P2 / bind@SEP $c_{write}$ / recall from $m$): G2 0.572 / 0.284
/ 0.808 / 0.246; G2B 0.649 / 0.443 / 1.000 / 0.473; **G2V 0.589 / 0.296 / 1.000 / 0.374**; G2V3
0.588 / 0.289 / 0.999 / 0.303; WK0 0.689 / 0.518 / 0.976 / 0.508.

Primary: **G2V - G2B recall from $m$ -0.099 [-0.139, -0.059], 1/15**: entirely below -0.03, so by
the pre-registered rule SEP supervision is better. G2V - G2B model acc -0.060 [-0.091, -0.029],
held-out P2 -0.147 [-0.283, -0.012]. Dose: G2V3 - G2V recall -0.070 [-0.104, -0.036] (below -0.03),
model acc -0.001 [-0.022, +0.020]. G2V - G2: recall +0.128, 15/15, but model acc +0.017 [-0.015,
+0.050] and held-out P2 +0.012, both including 0.

Reading: bind@SEP $c_{write}$ is 1.000 in G2V and 0.999 in G2V3, as in G2B, yet recall from $m$
and model accuracy stay far lower. So a linearly perfect pair identity in $c_{write}$ at SEP is not
enough: G2B's gain depends on supervising $c_{write}$ at the token where the pair is complete and
the write follows (SEP), and on the dose. The bind@SEP $c_{write}$ probe therefore does not predict
recall or accuracy across arms; recall from $m$ tracks accuracy better (G2V gains recall without a
measurable accuracy gain). Open: whether SEP matters through the memory write gates at that token.

**Pre-registration: Experiment B15, memory gate transplant (2026-12-21, no training; design by the
external reviewer after B14, `ChordNet_B15_Memory_Gate_Transplant_v1.0` in the review chat; owner:
night window, run the reviewer's suggestions).** Question: does G2B's advantage live in its learned
write/erase gates? `experiments/gate_transplant.py` replaces `memory.write_gate.*` and
`memory.erase_gate.*` (weight and bias, nothing else) of a recipient checkpoint by a donor's, then
runs the B12 probe protocol. Arms (15 seeds each, recipient seed $s$):
- **G2B<-G2:** G2B with the gates of G2 seed $s$. **G2<-G2B:** reciprocal.
- **Control G2B<-G2B':** G2B with the gates of G2B seed $(s+1) \bmod 15$; **G2<-G2'** likewise.
Added to the reviewer's design: the gates read $c_{write}$, whose basis differs between separately
trained models, so any transplant may break recall for that reason alone; the same-arm, other-seed
transplant measures this.
Primary (reviewer): G2B native - G2B<-G2, recall from $m$: CI entirely above +0.03 -> G2B's gates
matter; inside ±0.03 -> not needed; otherwise inconclusive. Interpretability rule (added): if the
control G2B native - G2B<-G2B' is also entirely above +0.03, a transplant breaks recall by basis
mismatch and the primary is read only against the control (G2B<-G2B' - G2B<-G2, same rule).
Secondary: G2<-G2B - G2 (do G2B's gates help G2?), model accuracy.

**Result, B15** (`outputs/b15/`, `outputs/b15_analysis.txt`; 60 probe runs). Means (model acc /
recall from $m$): G2 0.572 / 0.246; G2B 0.649 / 0.473; G2B<-G2 0.447 / 0.423; G2<-G2B 0.522 /
0.266; control G2B<-G2B' 0.242 / 0.239; control G2<-G2' 0.397 / 0.234. Paired: G2B - G2B<-G2
recall +0.049 [+0.035, +0.063] 15/15, acc +0.202; G2B - G2B<-G2B' recall +0.234 [+0.182, +0.286];
G2B<-G2B' - G2B<-G2 recall -0.185 [-0.234, -0.135]; G2<-G2B - G2 recall +0.021 [+0.016, +0.025],
acc -0.051.

Reading. The reviewer's rule alone gives "G2B's gates matter" (+0.049, CI above +0.03). The added
interpretability rule applies (control +0.234, above +0.03), and the read against the control has
the opposite sign, so the pre-registered contrast is **not interpretable**. Cause, found after the
fact: the control was badly chosen. G2 and G2B of the same seed start from the same initialisation
(the aux head is built after the model), so their $c_{write}$ bases stay close and a same-seed
transplant is mild; the other-seed control mixes unrelated bases and breaks the model (acc 0.24).
The control should have been same-seed. Descriptively, with this caveat: with G2's gates G2B
keeps recall 0.423 of its 0.473 (G2 0.246), i.e. about 78% of G2B's recall gain over G2 survives
G2's write/erase gates, and G2's own model gains only +0.021 from G2B's gates. So most of G2B's
gain lies upstream of the gates (in $c_{write}$ and candidate/read path), not in the gates; model
accuracy is more sensitive to the swap than recall (-0.202), so the decoder relies on the exact
gates.

**Pre-registration: Experiment B16, writer projection transplant (2026-12-21, no training; design
by the external reviewer after B15, `ChordNet_B16_Write_Projection_Transplant_v1.0` in the review
chat).** Same-seed transplant of the writer projection $W$ only (`pair_features.proj.*`, which in
`gru_gru` feeds only the memory; `experiments/gate_transplant.py --part writer_proj`): arms
**G2B<-G2-W** and reciprocal **G2<-G2B-W**, 15 paired seeds; **no-op control** G2B<-G2B-W (same
checkpoint as donor) must reproduce G2B exactly. Secondary: mean norm of $c_{write}$ and cosine
between native and transplanted $c_{write}$ (`outputs/b16_cwrite.py`), model accuracy.
Primary: G2B native - G2B<-G2-W, recall from $m$: CI entirely above +0.03 -> G2B's $W$ contributes
to the advantage; inside ±0.03 -> the specific learned $W$ is not needed; otherwise inconclusive.
As in B15, a same-seed transplant also changes the $c_{write}$ basis seen by the gates and
candidate; the cosine measures how much.

**Result, B16** (`outputs/b16/`, `outputs/b16_analysis.txt`). No-op control reproduces G2B exactly
(all differences 0.000). Means (model acc / bind@SEP $c_{write}$ / recall from $m$): G2 0.572 /
0.808 / 0.246; G2B 0.649 / 1.000 / 0.473; G2B<-G2-W 0.495 / 0.999 / 0.374; G2<-G2B-W 0.561 / 0.899
/ 0.255. Primary: **G2B - G2B<-G2-W recall from $m$ +0.099 [+0.081, +0.117], 15/15**, entirely
above +0.03: by the pre-registered rule G2B's learned $W$ contributes to the advantage. Model acc
+0.154 [+0.114, +0.193]. Reciprocal G2<-G2B-W - G2: recall +0.009 [+0.006, +0.013], bind
$c_{write}$ +0.091, acc -0.011 [-0.023, +0.001]. $c_{write}$: G2B norm 22.7 native vs 12.7 with
G2's $W$, cosine 0.46; G2 norm 10.6 vs 9.9, cosine 0.55.

Reading: removing G2B's $W$ costs about 44% of G2B's recall gain over G2 (0.099 of 0.227), while
bind@SEP $c_{write}$ stays 0.999, so the pair identity is still linearly present after G2's $W$
(it comes from G2B's trained state and features); G2's $W$ applied to G2B's features gives a
$c_{write}$ of half the norm. G2B's $W$ on G2's features raises bind (+0.091) but barely recall
(+0.009). So the gain needs G2B's $W$ and G2B's upstream state together; neither part alone moves
recall much. The cosine (0.46-0.55) shows a same-seed transplant changes $c_{write}$ a lot, so the
memory's gates and candidate see a shifted input; the split between "W" and "basis shift" is not
separated by this design. The $c_{write}$ norm (G2B 22.7 vs G2 10.6) is a candidate mechanism:
larger write features saturate the write gate and candidate more.

**B17, write-path statistics (2026-12-21, no training; design agreed with the reviewer after B16;
`experiments/diag_write_gates.py`, `outputs/b17/`).** Per arm, 15 seeds, 1024 fresh P8/G10
sequences: $\|c_{write}\|$, write gate $\sigma(W_w z)$, its fraction > 0.9, erase gate,
$|\tanh(W_m z)|$, at SEP, key/value tokens and gap tokens ($z = [c_{write}; m_t]$). Means:

| arm | $\|c_{write}\|$ SEP / kv | write SEP / kv / gap | write > 0.9 at SEP | erase SEP | $|cand|$ SEP |
|---|---|---|---|---|---|
| WK0 | 19.0 / 16.6 | 0.193 / 0.146 / 0.091 | 0.130 | 0.005 | 0.883 |
| W | 18.2 / 16.2 | 0.192 / 0.144 / 0.092 | 0.127 | 0.004 | 0.884 |
| G2 | 17.7 / 13.9 | 0.177 / 0.231 / 0.190 | 0.132 | 0.019 | 0.823 |
| G2B | 40.5 / 19.9 | 0.155 / 0.178 / 0.075 | 0.135 | 0.008 | 0.917 |
| G2N | 8.3 / 7.5 | 0.215 / 0.234 / 0.069 | 0.075 | 0.013 | 0.808 |
| G2V | 20.2 / 22.3 | 0.158 / 0.191 / 0.126 | 0.108 | 0.010 | 0.838 |

Reading: the norm hypothesis is not supported. The oscillator writers have a $c_{write}$ norm at SEP
like G2's (19.0 / 18.2 vs 17.7); only G2B's is large (40.5), so a large norm is G2B's route, not
the oscillator writer's. Write-gate saturation at SEP is the same in all arms (0.11-0.14). What
separates the oscillator writers from G2 is *when* they write: G2 writes as much on key/value and
gap tokens as at SEP (0.231 / 0.190 vs 0.177), the oscillator writers write about twice as much at
SEP as in the gap (0.193 vs 0.091), and G2 erases about 4x more at SEP (0.019 vs 0.005). G2B also
writes little in the gap (0.075). B18 (G2 with $c_{write} \times 2$) was conditional on B17
supporting the norm hypothesis and is not run.

**Pre-registration: Experiment B18, inference-time gate ablation (2026-12-21, no training; proposed
after B17 and agreed by the reviewer; replaces the gain test).** `experiments/gate_ablation.py`
sets a gate to 0 (logits $-\infty$ before the sigmoid, so before the memory update; candidate and
other gates unchanged) at chosen tokens, then runs the B12 probe protocol. Arms, 15 seeds each:
G2-gapW0, WK0-gapW0 (write gate 0 at the gap tokens $3P \ldots 3P+G-1$); G2-sepE0, WK0-sepE0
(erase gate 0 at every SEP). Primary: $\Delta = $ (G2-gapW0 - G2) - (WK0-gapW0 - WK0), recall from
$m$, paired over seeds: CI entirely above +0.03 -> removing gap writes helps G2 more than WK0; inside
±0.03 -> no practical difference; otherwise inconclusive. Secondary: the same contrast for sepE0;
model accuracy P8/G10. Held-out P2 is not measured by this protocol.

**Result, B18** (`outputs/b18/`, `outputs/b18_analysis.txt`). Recall from $m$: G2 0.246 -> gapW0
0.261, sepE0 0.246; WK0 0.508 -> 0.510, 0.509. Primary $\Delta$ (gap writes) **+0.013 [+0.009,
+0.016]**, 15/15: inside ±0.03, so no practical difference by the pre-registered rule (the effect on
G2 is real but small). SEP erase: $\Delta$ -0.000 [-0.002, +0.001]. Model accuracy: every effect
within ±0.01. Reading: G2's gap writes and SEP erasures, though larger than WK0's (B17), explain
almost none of the recall gap (0.262). The gap is already present right after the write at SEP:
bind@SEP read from $m$ is WK0 0.441 vs G2 0.174 in the same probe runs. The difference lies in
*what* is written at the pair (the candidate content and its gating together), not in when the
memory writes or erases.

**Pre-registration: Experiment B19, what the memory writes at a pair (2026-12-21, no training;
proposed after B18, agreed by the reviewer).** `experiments/probe_write_content.py`: at every SEP,
pair-identity probes (256 classes, B12 probe protocol and sequences) from the candidate
$\tanh(W_m z)$, the gated write $\sigma(W_w z) \odot$ cand, and the memory increment $\Delta m =
m_{t+1} - m_t$; plus their norm and effective rank. Arms WK0, G2, G2B, 15 seeds. Primary: WK0 - G2
bind from $\Delta m$: CI entirely above +0.03 -> WK0's increment carries the pair identity better;
inside ±0.03 -> equivalent; otherwise inconclusive. Reading: a difference already in the candidate
-> content of the write path; similar candidate but different gated write -> gate modulation;
difference only in $\Delta m$ -> interaction with the memory's state or bound.

**Result, B19** (`outputs/b19/`, `outputs/b19_analysis.txt`). Bind at SEP (cand / gated write /
$\Delta m$), effective rank of $\Delta m$, norm of $\Delta m$: WK0 0.791 / 0.704 / 0.685, 24.4, 1.12;
G2 0.419 / 0.245 / 0.234, 14.7, 1.16; G2B 0.966 / 0.783 / 0.773, 23.0, 1.14. Primary: **WK0 - G2
bind from $\Delta m$ +0.452 [+0.416, +0.487], 15/15**, entirely above +0.03: WK0's memory increment
carries the pair identity far better. WK0 - G2 in the candidate already +0.372 [+0.338, +0.405], in
the gated write +0.459 [+0.423, +0.495]. Across seeds bind from $\Delta m$ correlates with recall
from $m$ (WK0 +0.69, G2 +0.55, G2B +0.36). G2B - WK0: bind from $\Delta m$ +0.087 [+0.045, +0.129].

Reading: the difference is already in the candidate content (most of it), and G2's write gate
removes further pair information (0.419 -> 0.245) where WK0's removes less (0.791 -> 0.704); the
memory's bound adds nothing ($\Delta m$ ≈ gated write). WK0's increments are also higher-rank (24
vs 15 dimensions in use) at equal norm: the oscillator writer spreads each pair over more memory
dimensions. G2B's increments carry the pair identity even better than WK0's, yet its recall is
lower (0.473 vs 0.508), so linear decodability of the write is necessary but not the whole story.
Chain of the night (B13-B19): the oscillator writer's advantage on this task is a write-content
effect: candidate content that keeps the key x value conjunction and spreads it over more memory
dimensions; it can be largely reproduced in a GRU writer with a pair-identity loss at SEP (B13),
not by removing products (B13), changing the gate schedule (B18) or the write gain (B17).

**Pre-registration: Experiment B20, unsupervised write diversity (2026-12-21; design by the
external reviewer after B19, `ChordNet_B20_Write_Diversity_Regularization_v1.0` in the review
chat).** Question: can G2 reach the oscillator writer's write content without pair labels, by
spreading its write over more memory dimensions? Arm **G2DIV**: G2 plus $\lambda L_{div}$,
$L_{div} = \frac{1}{D(D-1)}\sum_{i \ne j} \mathrm{Corr}(c_i, c_j)^2$ over the memory candidate
$\tanh(W_m z)$ at every SEP of the minibatch (centred over the SEP examples; no labels, no head,
gates and memory update unchanged; `assoc_recall.py --aux-div`). $\lambda$ fixed before training:
G2 at init, seed 0, 10 fixed training minibatches, $\lambda = 0.1 \cdot$ mean
$\|\nabla L_{main}\| / \|\nabla L_{div}\|$ = **0.474** (`outputs/b20_calibrate.txt`). Seeds 0-14,
queue `outputs/q_b20`. Primary: G2DIV - G2, recall probe from $m$: CI entirely above +0.03 ->
practically relevant gain; inside ±0.03 -> equivalent; otherwise inconclusive. Secondary: model
accuracy P8/G10, held-out P2, bind from candidate and $\Delta m$, effective rank of $\Delta m$
(B19 protocol). A higher rank without higher recall means more spread, not more useful content.

**Result, B20** (`outputs/expB_assoc_b20_G2DIV_*`, `outputs/b20_analysis.txt`; 15 runs, none
failed; accuracy check max deviation 0.0078). Means: G2DIV model acc 0.576, held-out P2 0.257,
recall from $m$ 0.249, bind $c_{write}$ 0.856, bind cand 0.506, bind $\Delta m$ 0.328, rank
$\Delta m$ 15.5 (G2: 0.572, 0.284, 0.246, 0.808, 0.419, 0.234, 14.7). Primary: **G2DIV - G2 recall
from $m$ +0.003 [-0.011, +0.017]**, inside ±0.03: equivalent to G2. Secondary: model acc +0.004
[-0.015, +0.023], held-out P2 -0.027 [-0.072, +0.018]; bind $\Delta m$ +0.094 [+0.064, +0.124];
rank $\Delta m$ +0.76 [+0.02, +1.50]. G2DIV - WK0 recall -0.259, 0/15.

Reading: decorrelating the candidate at the calibrated weight barely raises the rank of the memory
increment (+0.8 of the 9.7 dimensions WK0 has over G2) and leaves recall and accuracy unchanged.
The pair identity in $\Delta m$ rises a little (+0.094) without any gain in recall. Unsupervised
decorrelation of the write does not reproduce the oscillator writer's write content; at this
weight it does not even reproduce its spread. Only the pair-identity loss at SEP (B13) has done so.

**Pre-registration: Experiment B21, WK0 with SEP pair-identity supervision (2026-12-21; design by
the external reviewer after B20, `ChordNet_B21_WK0_SEP_Supervision_v1.0` in the review chat).**
Question: does the supervision that lifted G2 (B13) add to the oscillator writer, or does WK0
already reach what it gives? Arm **WK0B**: WK0 plus the B13 auxiliary loss (linear 256-class head
outside the model on $c_{write}$ at every SEP, weight 0.1); everything else as WK0. Seeds 0-14,
queue `outputs/q_b21`. Primary: WK0B - WK0, recall probe from $m$: CI entirely above +0.03 -> the
oscillator writer has headroom the supervision uses; inside ±0.03 -> WK0 already gets this benefit
without supervision; otherwise inconclusive. Secondary: model accuracy P8/G10, held-out P2, bind
$c_{write}$ and $\Delta m$, WK0B - G2B. Higher bind without higher recall again separates
decodability from functional memory.

**Result, B21** (`outputs/expB_assoc_b21_WK0B_*`, `outputs/b21_analysis.txt`; 15 runs, none failed;
accuracy check max deviation 0.0039). WK0B means: model acc 0.713, held-out P2 0.443, recall from
$m$ 0.607, bind $\Delta m$ 0.854, rank $\Delta m$ 27.3 (WK0 0.689, 0.518, 0.508, 0.685, 24.4).
Primary: **WK0B - WK0 recall from $m$ +0.099 [+0.072, +0.126], 15/15**, entirely above +0.03: the
oscillator writer has headroom that the supervision uses. Secondary: model acc +0.024 [-0.010,
+0.058] (includes 0), held-out P2 -0.075 [-0.222, +0.071]; WK0B - G2B recall +0.135 [+0.097,
+0.172] 15/15, model acc +0.064 [+0.027, +0.101], with identical bind in candidate and $c_{write}$
(0.966, 1.000) but higher bind (+0.081) and rank (+4.2) in $\Delta m$.

Reading: with the same supervision the oscillator writer stays ahead of the GRU writer (recall
+0.135, accuracy +0.064), so G2B does not reach the oscillator writer's ceiling; the remaining
advantage lies between the candidate and the memory increment (same bind in the candidate, more
pair information and more dimensions in $\Delta m$). The recall gain of the supervision does not
carry into model accuracy or held-out P2 for WK0 (intervals include 0).

The external reviewer's synthesis of B13-B21 is kept as
`docs/ChordNet_B13-B21_Synthesis_and_Next_Phase_v1.0.md` (received 2026-12-21). Its proposal for the
next phase, B22: functional generalisation of WK0, WK0B and G2B, with model accuracy on one held-out
condition chosen before training as the primary endpoint (recommended: P16 at the trained gap;
contrast WK0B - G2B, margin ±0.03). Not started; it waits for the owner's approval. Its point 7,
that no speed conclusion follows, predates the timing in the next paragraph.

**Code review and optimisation (2026-12-21, no experiment; owner: "review, optimise").** Changes,
each checked against the code before it:
- *Unchanged results, verified.* With $\kappa = 0$ the model no longer computes resonance and the
  coupling gate, which the bank ignored (WK0 96.6 -> 90.5 ms per training step, 4 threads). The
  model build that ran before `set_seed` in the three training scripts is removed: `set_seed` resets
  every generator the build uses. After 60 training steps the weights of W, WK0, WKP and G2 are
  bit-identical to the old code, and a full retraining of WK0 seed 0 reproduces the stored
  `final_eval` exactly.
- *Root cause of the B12 loader bug.* `calibrated_scale` is now saved in checkpoints. Older
  checkpoints lack it and keep the value built at load time, so they still need a model built after
  `set_seed(training seed)`; `probe_writer.load_run` is the one loader the B12-B19 scripts use.
- *Bug.* `stability_report` ran without `no_grad` (the decorator sat on `_param_groups`), so the
  hooks of the auxiliary losses (B13, B20) also recorded its forward pass. This happened after the
  last training step and changed no result.
- *New, opt-in: `oscillator.integrator = closed_form`* (needs $\kappa = 0$). The $S$ Euler-Cromer
  substeps of a token with a constant force are one affine map per mode, $[x; v] \leftarrow
  P[x; v] + g\tanh(u)$, $P = A^S$ (`OscillatorBank.token_map`), computed once per chunk. Same
  arithmetic up to rounding: on the 15 trained WK0 checkpoints the logits differ by at most 8e-6 and
  no prediction changes (0 of 7680); accuracy P8/G10 is identical in every seed. Speed: WK0 56.1 ms
  per training step against 90.5 with the loop and 57.9 for G2, so the uncoupled oscillator writer
  costs about the same as a GRU writer; the "1.8-2.9x slower" above holds for the substep loop.
  Training is not bit-identical: rounding differences grow over 3000 steps (WK0 seed 0: P8/G10 0.707
  against 0.682, held-out P2 0.434 against 0.482, inside the seed spread), so an arm trained with
  `closed_form` is not seed-paired with the stored runs. Default stays `substeps`. Statistical
  equivalence of the two integrators over 15 seeds has not been tested.

**Pre-registration: Experiment B22, functional generalisation (2026-12-21; design by the external
reviewer, `docs/ChordNet_B13-B21_Synthesis_and_Next_Phase_v1.0.md`; prepared on the owner's request,
not started).** Question: does the better write representation of the supervised oscillator writer
show in what the model itself answers outside the trained condition? Arms as the reviewer set them:
WK0 (B7), WK0B (B21), G2B (B13); G2 (B6) is added as a descriptive reference. All four already have
15 trained seeds under one protocol, so **B22 trains nothing**: `experiments/eval_matrix.py`
evaluates the 60 checkpoints.
- **Cells**, one factor changed against the reference in-distribution P8/G10: P16/G10 (more pairs;
  training has 1-8), P8/G50 (longer gap; training has 0-10), held-out P8/G10 and held-out P2/G10
  (queried pair is a key-value combination with (key + value) mod 5 = 0, which training never
  shows). Checked in `configs/assoc.yaml` and `AssociativeRecallTask`: none of the three shifts
  occurs in training.
- **Data:** 4096 fresh sequences per cell and seed (64 batches, generator seed 2 000 000 + seed);
  the training script's final evaluation has 512. Check: stored P8/G10 accuracy must be reproduced
  exactly on the stored evaluation batches.
- **Primary** (reviewer): model accuracy at **in-distribution P16/G10, WK0B - G2B**, paired over
  seeds, 95% t-interval. CI entirely above +0.03 -> the supervised oscillator writer generalises
  better to more pairs; CI inside ±0.03 -> practical equivalence; otherwise inconclusive.
- **Secondary:** the same contrast in the other cells; WK0B - WK0, WK0 - G2B, G2B - G2 in every
  cell, each reported separately; recall from $m$ and bind from $\Delta m$ (existing probes).
  Cost: training time per step, tokens/s and peak resident memory, 300 steps of seed 0, 4 threads,
  one process at a time, twice, for WK0, WK0B, G2B, G2 and for WK0, WK0B with
  `integrator=closed_form` (timing only; those two runs are not evaluated).
- **Disclosure.** The stored `final_eval` of every run already holds these cells at 512 examples
  per seed. Seen before this pre-registration: P8/G10 and held-out P2/G10 of all arms (B13, B21),
  and P16/G10 of WK0 seed 0 only (0.416, during the code review). Not seen: P16/G10, P8/G50 and
  held-out P8/G10 of WK0B and G2B. A smoke test of the script on G2N seed 0 (not a B22 arm) gave
  held-out P8/G10 0.007, below chance 0.0625, so that cell may sit at the floor in every arm; it
  is reported, and held-out P2/G10 is then the informative held-out cell. The stored 512-example
  cells are reported next to the new ones as a consistency check, not as a second test.
- Driver `outputs/b22_run.py`, analysis `outputs/b22_analysis.py`; about 15 minutes on CPU.

**Result, B22** (`outputs/b22/`, `outputs/b22_analysis.txt`, `outputs/b22_timing.json`; owner: go).
All 60 checkpoints reproduce their stored P8/G10 accuracy exactly (max deviation 0.0000). Model
accuracy, mean of 15 seeds, 4096 examples per cell and seed:

| arm | P8/G10 | P16/G10 | P8/G50 | held-out P8/G10 | held-out P2/G10 |
|---|---|---|---|---|---|
| WK0 | 0.687 | 0.419 | 0.615 | 0.063 | 0.521 |
| WK0B | 0.707 | 0.435 | 0.630 | 0.069 | 0.448 |
| G2B | 0.649 | 0.388 | 0.577 | 0.041 | 0.452 |
| G2 | 0.575 | 0.340 | 0.549 | 0.008 | 0.289 |

Primary: **WK0B - G2B at P16/G10 +0.047 [+0.024, +0.070], 13/15**. The interval excludes 0 but
not +0.03, so by the pre-registered rule the result is **inconclusive**: the supervised oscillator
writer is ahead with more pairs, and the lead is not shown to exceed the practical margin. The
stored 512-example cells agree (+0.056 [+0.031, +0.081]).

Secondary. WK0B - G2B: P8/G10 +0.058 [+0.025, +0.091], P8/G50 +0.053 [+0.028, +0.078], held-out
P8/G10 +0.028 [+0.005, +0.050], held-out P2/G10 -0.004 [-0.131, +0.123]. WK0B - WK0: every
interval includes 0 (P16/G10 +0.017 [-0.009, +0.042]; held-out P2/G10 -0.073 [-0.224, +0.077]).
WK0 - G2B: P8/G10 +0.038 [+0.010, +0.066], P16/G10 +0.030 [+0.012, +0.049], P8/G50 +0.038 [+0.014,
+0.062]; held-out cells include 0. G2B - G2: positive in every cell (held-out P2/G10 +0.163
[+0.048, +0.278]). WK0 - G2: positive in every cell, 15/15 in four of five. Probes at P8/G10
(recall from $m$ / bind from $\Delta m$): WK0 0.508 / 0.685, WK0B 0.607 / 0.854, G2B 0.473 /
0.773, G2 0.246 / 0.234.

Reading:
- The oscillator writer's lead over the supervised GRU writer holds under both in-distribution
  shifts (more pairs, longer gap) at about the size it has at the trained condition (+0.05); it does
  not grow out of distribution.
- Held-out P8/G10 is at the floor (chance 0.0625) in every arm, as expected from the smoke test, and
  carries no information. On held-out P2/G10 the two supervised arms are tied and the interval is
  wide; no arm shows better use of unseen key-value combinations than WK0.
- The supervision (WK0B against WK0) raises the recall probe by 0.099 (B21) and model accuracy by
  0.02 or less in every cell, never clearly: the extra linearly readable content in $m$ is mostly
  not used by the reader.
- Cost (300 steps, seed 0, 4 threads, one process at a time, two repetitions, ms per step): WK0
  90.6 / 90.2, WK0B 94.3 / 92.2, G2B 59.4 / 59.0, G2 57.3 / 57.7; with `integrator=closed_form`
  WK0 56.2 / 56.3 and WK0B 57.5 / 57.8. Peak resident memory 943-960 MB in every arm. Parameters
  245 325 (oscillator writer) against 243 307. With the substep loop the oscillator writer is about
  1.55x slower than a GRU writer; with the closed form it costs the same. The closed-form runs were
  timed only, not evaluated (see the code review above).

**Pre-registration: Experiment B23, causal test of memory use (2026-12-21, no training; design by
the external reviewer after B22, `docs/ChordNet_B23_Causal_Memory_Read_Use_v1.0.md`; owner: go).**
Question: does the reader use the memory's own content when it answers, and does the SEP
supervision (WK0B against WK0) increase that use? `experiments/memory_swap.py` on the stored
checkpoints of WK0, WK0B, G2B (G2 descriptive), 15 seeds, on the B22 evaluation sequences (4096
per cell and seed): **intact**; **shuffle**, the memory $m_t$ the model reads is replaced by that of
the previous example of the batch (a fixed derangement, the same for every arm); **zero**, $m_t = 0$
(secondary; out of distribution).
- *Where.* The reviewer writes "at the query token". The scored output is the logits at the last
  token (ANSWER), and in this model the memory reaches an output only through the read of the same
  token, so the memory is replaced at the ANSWER token, before its read, and nowhere else. Check:
  intact accuracy must equal the B22 value exactly.
- **Primary:** cell P16/G10, $D$ = accuracy(intact) - accuracy(shuffle) per arm and seed;
  $\Delta = D_{WK0B} - D_{WK0}$, paired, 95% t-interval. CI entirely above +0.03 -> WK0B depends
  on its own memory more than WK0; inside ±0.03 -> no practically relevant increase; otherwise
  inconclusive.
- **Secondary:** $D_{G2B}$, $D_{WK0B} - D_{G2B}$, $D_{WK0} - D_{G2B}$; the zero condition; the same
  in P8/G50 and P8/G10. Added: under shuffle, how often the model answers the value that the donor
  example stores under the queried key (at P16 every example holds every key, so this is defined
  for all sequences). The reviewer's breakdown by query/key category is not included.
- *Note before the run.* Accuracy under shuffle need not fall to chance: the reader is a GRU cell
  that sees the whole sequence and can carry pairs in its own state. A smoke test on G2N seed 0
  (not a B23 arm) gave P16/G10 intact 0.323, shuffle 0.223, zero 0.259.

**Result, B23** (`outputs/b23/`, `outputs/b23_analysis.txt`; 60 checkpoints). Intact accuracy equals
the B22 value in every checkpoint and cell (max deviation 0.0000). Model accuracy, mean of 15 seeds
(intact / shuffle / zero; under shuffle, share of answers that are the donor's value for the key):

| arm | P16/G10 | follows donor | P8/G50 | P8/G10 |
|---|---|---|---|---|
| WK0 | 0.419 / 0.206 / 0.256 | 0.204 | 0.615 / 0.256 / 0.332 | 0.687 / 0.237 / 0.381 |
| WK0B | 0.435 / 0.151 / 0.194 | 0.275 | 0.630 / 0.176 / 0.233 | 0.707 / 0.160 / 0.271 |
| G2B | 0.388 / 0.201 / 0.250 | 0.184 | 0.577 / 0.248 / 0.323 | 0.649 / 0.235 / 0.377 |
| G2 | 0.340 / 0.233 / 0.275 | 0.132 | 0.549 / 0.277 / 0.412 | 0.575 / 0.276 / 0.434 |

Drop under shuffle at P16/G10: WK0 0.213, WK0B 0.284, G2B 0.187, G2 0.107, each 15/15. Primary:
**$\Delta = D_{WK0B} - D_{WK0}$ = +0.071 [+0.045, +0.098], 14/15**, entirely above +0.03: by the
pre-registered rule WK0B depends on its own memory more than WK0. The same in the other cells
(P8/G50 +0.095 [+0.070, +0.120]; P8/G10 +0.097 [+0.061, +0.133]) and under zero (+0.079 [+0.054,
+0.104]). Secondary at P16/G10: $D_{WK0B} - D_{G2B}$ +0.097 [+0.067, +0.126], 15/15; $D_{WK0} -
D_{G2B}$ +0.025 [-0.008, +0.059]; $D_{G2B} - D_{G2}$ +0.080 [+0.056, +0.105]. Follows donor:
WK0B - WK0 +0.072 [+0.056, +0.087], WK0B - G2B +0.092 [+0.073, +0.110], both 15/15.

Reading:
- Every arm uses the memory's own content: accuracy falls in all 60 checkpoints when the memory is
  swapped, and the model then often gives the donor's value.
- No arm depends on the memory alone. With a foreign memory, accuracy stays at 0.15-0.28, well
  above chance (0.0625): the reader, a GRU cell that sees the whole sequence, carries part of the
  pairs in its own state. In G2 this route gives 0.233 of its 0.340 at P16/G10.
- The SEP supervision moves the solution into the memory, without making it better: WK0B is 0.017
  above WK0 intact and 0.055 [0.039, 0.070] *below* it with a foreign memory, 0/15. The same holds
  against G2B. So B21's larger recall probe is used by the reader, and the reader's own route
  shrinks by about as much; that is why model accuracy barely moves (B21, B22).
- Without supervision, the oscillator writer does not make the model depend on memory more than
  the supervised GRU writer does ($D_{WK0} - D_{G2B}$ includes 0), although it is more accurate.
- Limits: one task; the swap at the last token is a strong intervention; a larger drop means more
  dependence on the memory, not a better memory.

After B23 the reviewer proposed training only the read path on frozen models. The owner chose a
different next step, proposed in the session and then endorsed by the reviewer (message relayed by
the owner): compare WK0 with stand-alone baselines first. The reader-training proposal is postponed.

**Pre-registration: Experiment B24, competitive baselines (2026-12-21; owner: go).** Every
comparison since B4 is against a GRU cell inside the ChordNet pipeline. Question: is the uncoupled
oscillator writer model (WK0) competitive with standard sequence models of the same size on this
task? The only earlier comparison (Experiment B, 2026-12-14) had 3 seeds, an older ChordNet
variant and 153k-parameter baselines; there the Transformer learned in 1 of 3 seeds.
- **Arms** (`experiments/xor_queue.py`): **WK0** (245 325 parameters); **BG**, one GRU layer,
  hidden 216, no selective memory (246 523); **BGM**, one GRU layer, hidden 208, with the selective
  memory (242 443); **BT**, causal pre-norm Transformer, 6 layers, width 64, 4 heads, feed-forward
  128, sinusoidal positions, no dropout, no memory (255 019). Baselines are `baselines.py` sized to
  WK0 (`--param-target 245325`; before, they were sized to plain ChordNet, 152 716). Shared with
  WK0: embedding, decoder, task, training data stream per seed, 3000 steps, batch 64, AdamW, weight
  decay, gradient clipping. Checked in the code: the Transformer is causal (subsequent mask), sees
  the whole sequence, and every model trains from scratch.
- **Tuning, the same budget for every arm:** learning rate in {0.0003, 0.001, 0.003, 0.01}, seeds
  100-102 (not used anywhere else), full protocol; per arm the rate with the highest mean
  in-distribution P8/G10 accuracy (a run that does not finish counts as 0). WK0 is tuned too; if its
  rate stays 0.003 the stored B7 runs are used, otherwise WK0 is retrained on seeds 0-14.
- **Final:** seeds 0-14 at the selected rate; evaluation with `experiments/eval_matrix.py` on the
  B22 sequences (4096 per cell and seed).
- **Primary** (reviewer): model accuracy at **P16/G10**, **WK0 - BG** and **WK0 - BT**, paired over
  seeds, 95% t-interval; each contrast is "above" (CI entirely above +0.03), "below" (entirely
  below -0.03), "equivalent" (inside ±0.03) or inconclusive. Reading fixed in advance: below both
  -> no evidence that WK0 is competitive on this task, and the current architecture is not pursued
  as an alternative to standard models (the write-path findings stay valid in their narrow frame);
  above the GRU and below the Transformer -> a possibly interesting recurrent alternative; above
  both -> a strong reason for wider tests.
- **Secondary:** the same contrasts at P8/G10, P8/G50, held-out P2/G10 (held-out P8/G10 reported);
  WK0 - BGM; per-seed accuracies, medians and the number of seeds that fail to learn; parameters;
  training and inference time.
- **Limits stated before the run.** (1) P16/G10 (61 tokens) and P8/G50 (77) are longer than any
  training sequence (37): a Transformer with absolute positions is tested outside its trained
  positions there, so P8/G10 is the comparison at the trained condition and P16/G10 a test of
  extrapolation; both are reported. (2) WK0's excitation scaling was developed on this task with
  seeds 0-14 (Phase 3.z); the baselines get the learning-rate search only, with fixed width and
  depth. (3) One synthetic task. (4) A run with non-finite loss is excluded from the paired
  contrasts and counted.
- Timing pilot (300 steps, seed 100, 4 threads, one process, rate 0.003): BG 22.4, BGM 38.2, BT 37.6
  ms per step. Driver `outputs/b24_run.py` (48 tuning runs, then 45 or 60 final runs), analysis
  `outputs/b24_analysis.py`.

**Result, B24** (`outputs/expB_assoc_b24*`, `outputs/b24/`, `outputs/b24_analysis.txt`; 48 tuning
and 45 final runs, none failed; every checkpoint reproduces its stored P8/G10 accuracy exactly).
Tuning (mean in-distribution P8/G10 over seeds 100-102, rates 0.0003 / 0.001 / 0.003 / 0.01): WK0
0.289 / 0.497 / **0.686** / 0.531; BG 0.304 / 0.441 / **0.563** / 0.314; BGM 0.269 / 0.266 /
**0.571** / 0.344; BT 0.261 / **0.848** / 0.199 / 0.117. WK0 stays at 0.003, so its stored B7 runs
are used. The Transformer needs 0.001; at 0.003, the rate of every earlier run, it does not learn,
which explains its failures in Experiment B. Model accuracy, mean of 15 seeds:

| arm | parameters | P8/G10 | P16/G10 | P8/G50 | held-out P8/G10 | held-out P2/G10 |
|---|---|---|---|---|---|---|
| WK0 | 245 325 | 0.687 | 0.419 | 0.615 | 0.063 | 0.521 |
| BG (GRU) | 246 523 | 0.557 | 0.310 | 0.556 | 0.004 | 0.240 |
| BGM (GRU + memory) | 242 443 | 0.556 | 0.307 | 0.551 | 0.002 | 0.169 |
| BT (Transformer) | 255 019 | 0.984 | 0.448 | 0.845 | 0.940 | 0.981 |

Primary, P16/G10: **WK0 - BG +0.109 [+0.092, +0.125], 15/15: above** the stand-alone GRU.
**WK0 - BT -0.030 [-0.085, +0.026], 6/15: inconclusive.** Secondary, WK0 - BT: P8/G10 **-0.297
[-0.321, -0.273]**, P8/G50 -0.230 [-0.312, -0.148], held-out P8/G10 -0.877 [-0.920, -0.834],
held-out P2/G10 -0.459 [-0.539, -0.379], each 0/15. WK0 - BG: P8/G10 +0.131 [+0.109, +0.152],
P8/G50 +0.059 [+0.039, +0.079], held-out P2/G10 +0.282 [+0.189, +0.375]; WK0 - BGM the same within
0.01 except held-out P2/G10 +0.353. All 15 Transformer seeds learn (P8/G10 0.91-1.00); its P16/G10
ranges 0.24-0.55 over seeds.

Cost. Training, ms per step, 4 threads, one process (pilot and B22): BG 22.4, BGM 38.2, BT 37.6,
WK0 90 with the substep loop and 56 with `closed_form`. Inference at P8/G10, ms per batch of 64:
BG 6.0, BGM 13.2, BT 14.7, WK0 52.5 (substep loop; `closed_form` not measured for inference).
The B22 statement that the closed form "costs the same as a GRU writer" holds against the GRU cell
inside the ChordNet pipeline (G2), not against these stand-alone models: WK0 trains 1.5x slower
than the Transformer and 2.5x slower than the GRU even with the closed form.

Reading (pre-registered cases):
- Against the GRU the case is "above": WK0 beats a stand-alone GRU of the same size in every cell,
  with or without the selective memory. The advantage of the oscillator writer is therefore not
  an artefact of the ChordNet pipeline handicapping its GRU control.
- Against the Transformer the primary contrast is inconclusive, and that is the weakest part of
  the Transformer's result, as limit (1) anticipated: P16/G10 lies beyond its trained positions,
  and it still matches WK0 there. At the trained condition it solves the task (0.984 against
  0.687), it holds up at the longer gap, and it is the only model that answers unseen key-value
  combinations (0.94-0.98, where every recurrent model is at or below chance for 8 pairs). It is
  also faster to train and to run.
- So: of the three pre-registered outcomes this is "above the GRU, not above the Transformer",
  with the Transformer far ahead wherever its positions are trained. On this task ChordNet is not
  competitive with an attention model of the same size; it is a better recurrent model than a
  plain GRU. The write-path findings (B5-B23) stay valid in their frame. One synthetic task,
  one model size.

**Pre-registration: Experiment B25, harmonic phase relations between signal channels (2026-12-21;
owner: go, with the reviewer's conditions relayed by the owner: ChordNet with and without coupling,
GRU, causal Transformer, 15 seeds, comparable size, equal tuning budget, timing pilot, and a class
that depends on relations and phase synchrony between channels, not on single frequencies).** First
test outside associative memory and the first on real-valued signals; it puts the original idea
(oscillators, harmonic resonance, coupling) on its home ground.
- **Task** (`PhasePairTask`, `configs/phase.yaml`): four channels, 32 steps, in two harmonic pairs.
  A pair has a fundamental $\sin\theta$, $\theta = \omega t + \varphi$, and a harmonic
  $\cos(2\theta + \psi)$; which channel is the fundamental is random. In the locked pair
  $\psi = 0$; in the other pair $\psi \in [\pi/3, 5\pi/3]$. The class is which of the six channel
  pairs is locked. Fundamentals $\omega \in [0.5, 0.65] \cup [0.8, 0.95]$ rad per step (harmonics
  1.0-1.9; the oscillators start at 0.5-3.0 rad per token), random phases, noise std 0.5 on
  amplitude 1. A single channel carries no class information, and neither does the correlation of
  two channels (a fundamental and its harmonic are uncorrelated for every $\psi$): the class is a
  cross-frequency phase relation. The 1:2 ratios alone give accuracy 0.5; chance is 1/6.
- **Input.** Real-valued input replaces the embedding table by a linear layer in every model
  (`model.input_dim`); the class is read at the last step. `experiments/phase_pairs.py`.
- **Arms** (`xor_queue.py`): **PC1** ChordNet with coupling and harmonic resonance ($\kappa = 1$,
  learned frequencies, `calibrated_global` excitation, selective memory), 145 512 parameters;
  **PC0** the same with $\kappa = 0$; **PG** one GRU layer, 138 238; **PT** causal pre-norm
  Transformer, 3 layers, width 64, 147 398. Baselines as in B24, sized to ChordNet.
- **Protocol** as B24: 3000 steps, batch 64; learning rate per arm from {0.0003, 0.001, 0.003, 0.01}
  on seeds 100-102 by mean in-distribution accuracy; then seeds 0-14. Final evaluation, 4096
  sequences per cell and seed: trained condition; noise 0.7; length 64; fundamentals in the unseen
  band [0.65, 0.8].
- **Primary:** accuracy at the trained condition, paired over seeds, 95% t-interval, margin ±0.03
  ("above", "below", "equivalent", inconclusive): **PC1 - PG**, **PC1 - PT**, and **PC1 - PC0**
  (does coupling with resonance contribute; so far it never has). Reading fixed in advance: PC1
  above both baselines -> the original idea has support on its home ground and wider tests follow;
  PC1 not above the GRU -> even on a task built on harmonic phase relations the oscillator model
  shows no advantage; PC1 - PC0 inside ±0.03 -> coupling and resonance again add nothing.
- **Secondary:** the same contrasts in the three shifted cells; PC0 against the baselines;
  per-seed accuracies; training time.
- **How the task was fixed, before any ChordNet run on it.** (1) A first version (class = the pair
  of channels with the same frequency and the same phase) was dropped after a pilot on seed 100:
  the correlation of two channels solves it (0.77 at noise 1.0) and GRU, Transformer and ChordNet
  (300 steps) all reached the noise ceiling (0.81-0.82) within 250-300 steps. ChordNet was seen
  only on that version (unseen-frequency cell 0.61-0.64 against 0.82 for the baselines). (2) The
  noise of the present version was set with the baselines only, seed 100, by a rule set
  beforehand: the best baseline must lie between the frequency-only level 0.5 and the ceiling.
  Noise 0.3: GRU 0.994, Transformer 0.934 (GRU at the ceiling). Noise 0.7: 0.438 and 0.403 (the
  phase part is not learned). Noise 0.5: GRU 0.958; chosen.
- **Limits.** One synthetic task, made for this test; small headroom above the GRU at the trained
  condition (the noise 0.7 cell has more); a win here would show an advantage on the model's home
  ground, not in general.
- Timing pilot (ms per training step, one process): PC1 383 (4 threads) / 486 (1 thread), PC0
  220, PG 23-32, PT 30-50. Driver `outputs/b25_run.py`: 24 processes with one thread each, 48
  tuning and 60 final runs.

**Result, B25** (`outputs/expP_phase_b25*`, `outputs/b25/tuning.json`, `outputs/b25_analysis.txt`;
48 tuning and 60 final runs, all finished). Run note: the first two launches lost jobs at start
with "CUDA device busy": the optimizer opens a CUDA context even in a CPU run, and 24 processes at
once exceed what the card allows. CPU workers now run with `CUDA_VISIBLE_DEVICES=-1`; the lost jobs
were requeued; nothing in the computation changes. Tuning (mean accuracy at the trained condition,
rates 0.0003 / 0.001 / 0.003 / 0.01): PC1 0.960 / **0.962** / 0.700 / 0.422; PC0 **0.964** / 0.957
/ 0.797 / 0.472; PG 0.934 / **0.966** / 0.956 / 0.545; PT 0.660 / **0.855** / 0.602 / 0.184.
Accuracy, 15 seeds, mean (median):

| arm | trained condition | noise 0.7 | length 64 | unseen frequencies |
|---|---|---|---|---|
| PC1, ChordNet $\kappa = 1$ | 0.922 (0.963) | 0.820 (0.853) | 0.948 (0.989) | 0.858 (0.913) |
| PC0, ChordNet $\kappa = 0$ | 0.956 (0.961) | 0.863 (0.868) | 0.973 (0.983) | 0.873 (0.910) |
| PG, GRU | 0.962 (0.963) | 0.797 (0.802) | 0.993 (0.993) | 0.953 (0.957) |
| PT, Transformer | 0.785 (0.793) | 0.540 (0.531) | 0.746 (0.744) | 0.757 (0.758) |

Primary, trained condition: **PC1 - PG -0.039 [-0.106, +0.028], 8/15: inconclusive, not above**
(two of 15 PC1 seeds end at 0.50 and 0.86; the medians are equal). **PC1 - PT +0.138 [+0.057,
+0.219], 14/15: above.** **PC1 - PC0 -0.034 [-0.100, +0.032], 5/15: inconclusive**, with the sign
against coupling. Secondary: PC0 - PG at the trained condition -0.005 [-0.017, +0.007], equivalent;
noise 0.7 **+0.066 [+0.047, +0.086], 14/15**; length 64 -0.019 [-0.033, -0.006]; unseen frequencies
**-0.080 [-0.124, -0.036], 1/15**. PC1 - PG: noise +0.024 [-0.035, +0.083], unseen frequencies
-0.095 [-0.182, -0.008], 0/15. PC1 - PC0 in the shifted cells: every interval includes 0, every
mean at or below 0. PG - PT: +0.18 to +0.26 in every cell, 15/15. Training time in the queue (one
thread, ms per step): PC1 737, PC0 328, PG 51, PT 86.

Reading (pre-registered cases):
- "PC1 not above the GRU": on a task built on harmonic phase relations between channels, the
  oscillator model with coupling and resonance shows no advantage over a GRU of the same size at
  the trained condition, and is 14 times slower to train.
- Coupling with harmonic resonance again contributes nothing: no contrast PC1 - PC0 is above 0, and
  with coupling two seeds fail to reach the level every uncoupled seed reaches.
- The oscillator bank itself (PC0) matches the GRU at the trained condition, is more robust to
  added noise (+0.066), and is worse at fundamentals between the trained bands (-0.080) and at
  twice the length: its fixed set of frequencies filters noise and generalises less across
  frequency.
- The Transformer is the weakest model here (0.785), the reverse of B24. Which architecture wins
  depends on the task; no model is ahead on both.
- Limits as stated: headroom above the GRU at the trained condition is small (0.962; the simple
  third-order classifier gives 0.61 at this noise, so the ceiling is unknown but near); one
  synthetic task; the earlier rate 0.003 is poor for ChordNet here (0.700).
- With B24: the original idea, computation through coupled resonant oscillators, has no support
  in any test so far. What remains is the uncoupled bank as a recurrent feature map: better than a
  GRU on associative recall (B24), equal to it here, and more expensive in both.

**Direction after B25 (owner, 2026-12-21).** The owner's idea is that information is *recorded*
through resonance and vibration patterns, not that computation or intelligence arises from
resonance; the reviewer's proposal to replace it by "dynamic relations between signals" was
rejected by the owner. What B5-B25 tested is an oscillator transport that writes into an ordinary
vector memory $m$; the record itself was never resonant (without $m$ the damped oscillators do not
hold the pairs, B4). Next is therefore the memory branch, CNRM (Phase 3.y below). The owner skips
the separate Pulse/Chord step of that plan: CNRM-0 asks the same question (interaction pattern
against a plain vector) in the form of a memory. Night window to 07:00 on 2026-12-22 with the usual
loop (result to the reviewer, its proposal, next pre-registered step).

**Pre-registration: CNRM-0, a resonant record against vector memories of equal size (2026-12-21;
owner: prepare, start at 23:45).** Question: does a record written as phases and amplitudes on a
bank of resonators store and return key-value pairs better than a vector memory with the same
number of state values?
- **Test** (`src/chordnet/cnrm.py`, `experiments/cnrm0.py`, `configs/cnrm0.yaml`): an episode
  writes $P$ pairs and asks one query. Keys are fresh random unit vectors in 16 dimensions in every
  episode, so no key can be memorised; values are 16 classes; a query key that was never written
  has the answer "none" (class 17, 15% of training queries). There is no sequence model: the memory
  receives key and value of a pair together. Training: $P$ uniform in 1-16, 4000 steps, batch 256.
- **Memories**, each with a state of 64 real numbers, the same key projection, value embedding and
  read-out network:
  **MR resonant trace**: 32 resonators; a key sets a phase per resonator, a value a complex
  amplitude; a pair is their product and pairs superpose, $z = \sum_p e^{i\theta(k_p)} u(v_p)$;
  reading demodulates with the query's phases, $r = z\,e^{-i\theta(q)}$, so the matching pair adds
  up in phase and the others arrive with unrelated phases. No time evolution (that is CNRM-1) and
  no coupling (B25). Write path 6 240 parameters.
  **MP real product**: $m = \sum_p a(k_p) \odot b(v_p)$, read $m \odot a(q)$, $a$, $b$ linear;
  multiplicative binding without phases (8 320).
  **MV plain vector**: $m = \sum_p g(k_p, v_p)$, $g$ a one-hidden-layer network (41 366).
  **MG gated**: the existing `SelectiveMemory`, written pair by pair (41 280).
  **MA attention** (reference, not bounded): keeps every pair, dot-product attention.
- **Protocol** as B24/B25: learning rate per arm from {0.0003, 0.001, 0.003, 0.01} on seeds 100-102
  by mean accuracy at 16 pairs, then seeds 0-14; 4096 episodes per evaluation cell and seed.
- **Cells:** 1, 2, 4, 8, 16, 32 pairs (32 is above the trained maximum); at 8 pairs a noisy query
  (noise norm 0.5 and 1.0 of the unit key), similar keys (every other stored key at cosine 0.7 to
  the queried one); at 16 pairs the oldest and the newest written pair; at 8 pairs absent keys
  (share answered "none").
- **Primary:** accuracy at **16 pairs**, paired over seeds, 95% t-interval, margin ±0.03: **MR -
  MV** (the plan's drop rule: CNRM must beat a plain vector memory), **MR - MG**, and **MR - MP**.
  Reading fixed in advance: MR above MV and MG -> a resonant record holds bound pairs that these
  vector memories of the same size do not; MR not above MV -> CNRM is dropped, as the plan says.
  MR above MP -> the phase code adds something over real multiplicative binding; MR equivalent to
  or below MP -> the gain comes from multiplicative binding, not from resonance as such.
  Attention shows what an unbounded content-addressed memory reaches.
- **Seen before this pre-registration.** Timing, 300 steps, seed 100, ms per step, CPU one thread /
  GPU: MR 7.1 / 9.9, MV 12.1 / 6.5, MG 16.8 / 20.7, MA 4.2 / 7.0; the runs take about a minute, so
  everything runs on CPU, 24 processes. Difficulty pilot with the controls only (seed 100, rate
  0.003): MA 1.00 / 0.998 / 0.984 / 0.811 at 1 / 8 / 16 / 32 pairs; MV 1.00 / 0.240 / 0.152 /
  0.046 and MG 1.00 / 0.240 / 0.130 / 0.029, with 0.53 at 2 pairs: at that rate they return one of
  the stored values but do not bind it to its key. MP was added after this pilot and has not been
  run. MR was run only for timing and in a 40-step test of the driver (16-pair accuracy 0.45 at
  rate 0.01 after 40 steps, 256 episodes; attention 0.97 in the same test).
- **Limits.** The resonant trace is phasor (holographic) binding with learned encoders, a known
  kind of associative memory (not checked against the literature in this session); MR and MP have
  the binding built in while MV and MG must learn it, which is the hypothesis under test, and
  they have 5-6 times more write-path parameters. A pure memory test says nothing yet about use
  inside a sequence model. Driver `outputs/cnrm_run.py`, analysis `outputs/cnrm_analysis.py`.

**Result, CNRM-0** (`outputs/cnrm0_c0*`, `outputs/c0/tuning.json`, `outputs/c0_analysis.txt`; 60
tuning and 75 final runs, none failed; started at once on the owner's word, not at 23:45). Selected
rates: MR 0.01, MP 0.001, MV 0.0003, MG 0.001, MA 0.01. Accuracy, mean of 15 seeds (chance 0.059):

| memory | 2 | 4 | 8 | 16 | 32 pairs | noisy query 0.5 / 1.0 | similar keys | oldest / newest | absent |
|---|---|---|---|---|---|---|---|---|---|
| MR resonant | 1.000 | 0.991 | 0.829 | 0.534 | 0.305 | 0.056 / 0.039 | 0.830 | 0.526 / 0.526 | 0.490 |
| MP real product | 1.000 | 0.971 | 0.799 | 0.539 | 0.325 | 0.712 / 0.527 | 0.362 | 0.539 / 0.538 | 0.425 |
| MV plain vector | 0.532 | 0.336 | 0.249 | 0.178 | 0.116 | 0.246 / 0.249 | 0.244 | 0.178 / 0.174 | 0.092 |
| MG gated $m$ | 0.530 | 0.336 | 0.236 | 0.118 | 0.048 | 0.234 / 0.238 | 0.232 | 0.111 / 0.164 | 0.116 |
| MA attention | 1.000 | 0.999 | 0.997 | 0.985 | 0.894 | 0.970 / 0.707 | 0.009 | 0.984 / 0.984 | 0.851 |

Primary, 16 pairs: **MR - MV +0.356 [+0.343, +0.368]** and **MR - MG +0.416 [+0.402, +0.430]**,
both 15/15: above. **MR - MP -0.005 [-0.018, +0.008]: equivalent.** MR - MA -0.451.

Reading (pre-registered cases):
- The drop rule is passed: the resonant record holds bound pairs where the plain vector memory and
  the existing gated memory of the same state size do not. Those two never learn the binding at any
  of the four rates: with 2 pairs they are at 0.53, they return a stored value without its key.
- The gain is multiplicative binding, not resonance as such: the real product memory reaches the
  same accuracy at 16 pairs, and at every number of pairs the two are within 0.03.
- The phase code differs in *how* it addresses, and sharply. With every other key at cosine 0.7 to
  the queried one MR keeps its accuracy (0.830 against 0.829 without similar keys); MP falls to
  0.362 and attention to 0.009. With a noisy query (cosine about 0.89 to the true key) MR falls to
  0.056, below chance, while MP keeps 0.712 and attention 0.970. The learned phases turn fast
  with the key, so a small change of the key decorrelates the whole pattern: the same property
  separates similar keys and rejects an imprecise cue. MP and attention have the opposite profile.
- Capacity: 64 state values hold 8 pairs at 0.83 and 16 at 0.53 in both binding memories;
  attention, which keeps every pair, holds 16 at 0.985. Order of writing does not matter for the
  superposition memories (oldest = newest), it does for the gated one. Absent keys are recognised
  about half the time by MR and MP, 0.85 by attention.
- Limits as stated: a pure memory test; noisy queries and similar keys were never seen in training.

**Pre-registration: CNRM-0b, tolerance and separation together (2026-12-21 night; design by the
external reviewer after CNRM-0; owner: night loop to 07:00).** CNRM-0 left one open point: the
phase code separates similar keys and fails on an imprecise cue, the real product memory does the
reverse, and neither was trained for either. Question: when both are trained, can the resonant
record have tolerance and separation at once, better than the real product memory?
- Arms MR, MP, and MA as reference, retrained (`configs/cnrm0b.yaml`). As CNRM-0 except the
  training episodes: a batch has a noisy query (std 0.5) with probability 0.5 and, independently,
  similar keys (cosine 0.7) with probability 0.5, so a quarter of the batches is clean, a quarter
  has both. The reviewer asked for 16 pairs in every training episode; the number of pairs stays
  uniform in 1-16 as in CNRM-0, so that only the training distribution of queries and keys changes
  and the capacity cells stay comparable.
- New cells at 8 and 16 pairs: noisy query, similar keys, and both together.
- Learning rate per arm as before, chosen on the primary cell on seeds 100-102; then seeds 0-14.
- **Primary** (reviewer): accuracy at 16 pairs with a noisy query and similar keys together,
  **MR - MP**; success if the lower end of the 95% interval is above +0.03. MR succeeds -> a
  resonant record can give tolerance to an imprecise cue and separation of similar items at once,
  better than real multiplicative binding. Otherwise the present phase code has a real limit
  there. Secondary: the same contrast at 8 pairs (16 pairs is near the capacity of both memories,
  0.53 clean in CNRM-0, so differences may be compressed there); each shift alone; the clean
  capacity cells against CNRM-0.

**Result, CNRM-0b** (`outputs/cnrm0_c0b*`, `outputs/c0b_analysis.txt`; 36 tuning and 45 final runs,
none failed). Rates: MR 0.001, MP 0.001, MA 0.003. Accuracy, mean of 15 seeds:

| memory | 8 pairs: clean / noisy / similar / both | 16 pairs: clean / noisy / similar / both | absent |
|---|---|---|---|
| MR resonant | 0.764 / 0.480 / 0.711 / 0.492 | 0.444 / 0.264 / 0.467 / 0.318 | 0.642 |
| MP real product | 0.721 / 0.627 / 0.366 / 0.351 | 0.465 / 0.401 / 0.251 / 0.238 | 0.590 |
| MA attention | 1.000 / 0.999 / 1.000 / 0.883 | 1.000 / 0.998 / 1.000 / 0.812 | 0.364 |

Primary, 16 pairs, noisy query and similar keys together: **MR - MP +0.080 [+0.076, +0.084],
15/15**; the lower end is above +0.03: success by the reviewer's rule. At 8 pairs +0.140 [+0.133,
+0.148], 15/15. Each shift alone: similar keys MR - MP +0.344 (8 pairs) and +0.217 (16), 15/15;
noisy query -0.147 and -0.137, 0/15. Clean: 8 pairs +0.043 [+0.031, +0.055], 16 pairs -0.021
[-0.040, -0.002].

Reading:
- Trained on both, the resonant record gains tolerance to an imprecise cue (0.056 -> 0.480 at 8
  pairs) and keeps most of its separation of similar keys (0.830 -> 0.711). The real product
  memory does not learn to separate similar keys (0.362 -> 0.366). When both shifts occur
  together the resonant record is ahead at 8 and at 16 pairs, in every seed.
- The real product memory stays better on a noisy query alone. The two memories sit at different
  points of a tolerance-separation trade-off; the phase code can move along it by training, the
  real product did not.
- The price of the broader training is small in the clean cells (MR 8 pairs 0.829 -> 0.764).
- Attention, trained the same way, solves every cell but the combined one (0.81-0.88) and absent
  keys (0.364); it keeps every pair, so it is not bounded to 64 state values.

**Pre-registration: CNRM-0c, capacity against state size (2026-12-21 night; proposed after CNRM-0b
and adopted by the external reviewer).** Question: does the resonant record scale, or does it only
code a few items well? Arms MR and MP with a state of 128, 256 and 512 real numbers (64, 128, 256
resonators; `--state-dim`), trained and tuned exactly as CNRM-0b; the 64-value arms and the
attention reference are the CNRM-0b runs. Seeds 0-14.
- **Primary** (reviewer): the smallest state size at which MR reaches a mean accuracy of at least
  0.95 at 16 pairs in the clean cell; "not reached" is a possible outcome.
- **Secondary:** MR - MP at every size in the combined cell (noisy query and similar keys, 16
  pairs), margin ±0.03; the size needed for 0.95 in the combined cell; the curves of accuracy
  against state size for the four cells at 16 pairs and for 32 pairs.
- **Equal budget, reported separately** (reviewer): attention keeps every pair, 16 x (64 + 64)
  projected values for 16 pairs (a raw pair is 16 key values and one of 16 classes); a bounded
  memory of 512 values is compared with it at 16 and 32 pairs as a description, not a test.
- Seen before: CNRM-0b only (64 values: MR 0.444 clean and 0.318 combined at 16 pairs).

**Result, CNRM-0c** (`outputs/cnrm0_c0c*`, `outputs/c0c_curves.py`, `outputs/c0c_curves.txt`; 72
tuning and 90 final runs, none failed). Rates: MR 0.001 / 0.003 / 0.003 and MP 0.001 at 128 / 256 /
512. Accuracy, mean of 15 seeds, by state size (64 is CNRM-0b):

| memory, state | 8 pairs | 16 pairs | 32 pairs | 16: noisy | 16: similar | 16: both | absent |
|---|---|---|---|---|---|---|---|
| MR 64 | 0.764 | 0.444 | 0.241 | 0.264 | 0.467 | 0.318 | 0.642 |
| MR 128 | 0.957 | 0.754 | 0.500 | 0.441 | 0.655 | 0.419 | 0.742 |
| MR 256 | 0.998 | 0.913 | 0.602 | 0.507 | 0.854 | 0.559 | 0.860 |
| MR 512 | 1.000 | 0.991 | 0.834 | 0.655 | 0.951 | 0.678 | 0.940 |
| MP 64 | 0.721 | 0.465 | 0.289 | 0.401 | 0.251 | 0.238 | 0.590 |
| MP 128 | 0.914 | 0.709 | 0.476 | 0.618 | 0.274 | 0.265 | 0.692 |
| MP 256 | 0.958 | 0.816 | 0.535 | 0.719 | 0.433 | 0.379 | 0.756 |
| MP 512 | 0.959 | 0.831 | 0.489 | 0.734 | 0.685 | 0.541 | 0.780 |
| MA attention | 1.000 | 1.000 | 1.000 | 0.998 | 1.000 | 0.812 | 0.364 |

Primary: **MR reaches 0.95 at 16 clean pairs with 512 state values (0.991)**; at 256 it has 0.913.
The real product memory does not reach it at any size (0.831 at 512). In the combined cell neither
reaches 0.95 (MR 0.678 at 512). Secondary, MR - MP at 16 pairs: clean -0.021 / +0.045 / +0.097 /
**+0.160 [+0.145, +0.175]** at 64 / 128 / 256 / 512; combined +0.080 / +0.153 / +0.180 / +0.136, every
interval above +0.03, 15/15; noisy query alone -0.137 / -0.177 / -0.212 / -0.080 (MP better); 32
pairs at 512: +0.345 [+0.299, +0.391].

Reading:
- The resonant record scales with the number of resonators: accuracy at 16 pairs rises at every
  doubling and reaches 0.99 with 256 resonators, and with twice the trained number of pairs it
  still gives 0.834. The real product memory levels off near 0.83 from 256 values on and does not
  extrapolate (0.49 at 32 pairs). The two were equal at 64 values (CNRM-0); the phase code is the
  better use of a larger state.
- The trade-off of CNRM-0b holds at every size: MR ahead with similar keys and in the combined
  cell, MP ahead with a noisy query alone.
- Equal budget, as a description: 16 pairs are 16 x 17 = 272 raw numbers (a 16-value key and a
  class). MR needs 512 state values for 0.99, about twice the raw size, and 128 values (half the raw
  size) give 0.75. Attention over the stored pairs answers 1.000 from the raw list. As a
  compressed store the resonant record is not ahead of keeping the pairs; what it offers is a
  fixed-size state, superposition without addresses, and no growth with the number of pairs.
- Cost: MR training time grows about linearly with the state (15 -> 178 ms per step in the queue).

**Pre-registration: CNRM-1, time evolution of the record (2026-12-22 night; design by the external
reviewer after CNRM-0c).** A static superposition has no time: the order of writing leaves no mark
(CNRM-0: oldest = newest). Question: does letting the resonators turn after a write add a function
(when a pair was written, which of two values under one key is the later one) without costing the
basic retrieval?
- **Arms**, 512 state values (256 resonators), seeds 0-14: **MR512 static** (control) and **MT512
  rotating**: resonator $n$ turns at a learned frequency $\omega_n$ (start: log-spaced 0.02-3.0 rad
  per step, one write = one step), so a pair written $a$ steps before the read arrives as
  $e^{i\theta(k)} u(v) e^{i\omega a}$. Rotation only: no damping, no further mechanism (reviewer).
- **Episodes** (`configs/cnrm1.yaml`): as CNRM-0b, and the read comes 0-16 steps after the last
  write (one gap per batch); in a quarter of the batches the queried key was written twice with
  different values and the later one is the answer. Both arms have a second output that predicts
  the age of the queried pair (steps since its write, 64 classes; trained on present queries).
- **Cells** at gap 8 unless stated: 8, 16, 32 pairs; 16 pairs at gap 0, 16, 32 (32 is above the
  trained range); 16 pairs with a noisy query, similar keys, both; overwritten key at 2 and 8
  pairs; absent keys. Each cell gives value accuracy and age accuracy.
- Learning rate per arm on seeds 100-102 by value accuracy at 16 pairs.
- **Primary:** age accuracy at 16 pairs, **MT512 - MR512**; success (reviewer's rule): the lower
  end of the 95% interval above +0.03, and value accuracy at 16 pairs not lower by more than 0.03
  (its interval above -0.03). The reviewer named "retrieval after different time gaps" as the
  primary task; the static record does not depend on the gap at all, so the gain of rotation can
  only show in what depends on time: the age, and the overwritten key (secondary). If it fails, no
  damping is added to rescue it (reviewer).
- **Secondary:** value accuracy with an overwritten key (a static sum holds both values with no
  mark of order, so 0.5 is its ceiling there); value and age accuracy against the gap, including
  the untrained gap 32; the CNRM-0c cells.

**Result, CNRM-1** (`outputs/cnrm0_c1*`, `outputs/c1_analysis.txt`; 24 tuning and 30 final runs,
none failed). Rates: MT512 0.003, MR512 0.001. Mean of 15 seeds, value accuracy / age accuracy:

| cell (gap 8 unless stated) | MT512 rotating | MR512 static |
|---|---|---|
| 8 pairs | 0.998 / 0.994 | 1.000 / 0.086 |
| 16 pairs | 0.896 / 0.906 | 0.992 / 0.062 |
| 32 pairs | 0.389 / 0.398 | 0.835 / 0.031 |
| 16 pairs, gap 0 | 0.900 / 0.903 | 0.991 / 0.040 |
| 16 pairs, gap 16 | 0.804 / 0.733 | 0.992 / 0.023 |
| 16 pairs, gap 32 (untrained) | 0.185 / 0.000 | 0.991 / 0.000 |
| 16 pairs, noisy query | 0.489 / 0.688 | 0.692 / 0.060 |
| 16 pairs, similar keys | 0.802 / 0.834 | 0.907 / 0.062 |
| 16 pairs, both | 0.518 / 0.498 | 0.599 / 0.062 |
| overwritten key, 2 pairs | 0.502 / 0.954 | 0.502 / 0.030 |
| overwritten key, 8 pairs | 0.504 / 0.742 | 0.501 / 0.078 |
| absent keys | 0.904 | 0.914 |

Primary: age accuracy at 16 pairs **MT512 - MR512 +0.844 [+0.836, +0.853], 15/15**; value accuracy
at 16 pairs **-0.096 [-0.109, -0.082], 0/15**. The first condition holds, the second (no loss above
0.03 in basic retrieval) does not: **not a success by the pre-registered rule.**

Reading:
- Rotation does put time into the record: the age of a pair is read at 0.91 where the static
  record has none (0.06, the prior). This holds with a noisy query and with similar keys.
- It costs retrieval as soon as the memory is loaded: nothing at 8 pairs (-0.002), 0.096 at 16,
  0.446 at 32, and more as the gap grows (0.900 at gap 0, 0.804 at gap 16). The phase of a stored
  value is turned by an amount the reader does not know, so less of the trace is usable for the
  value.
- It does not extrapolate in time: at the untrained gap 32 value accuracy falls to 0.185 and the
  age to 0, where the static record is untouched by the gap (0.991).
- Knowing when is not used for which: with a key written twice both arms answer the later value
  half the time (0.50), although the rotating arm reports an age for the query (0.95 at 2 pairs).
- By the reviewer's condition no damping is added to rescue this. The static record stays the
  better memory for retrieval; time evolution in this simple form adds a time stamp at a price.

**Pre-registration: CNRM-2, the resonant record as the memory of a sequence model (2026-12-22
night; proposed after CNRM-1 and adopted by the external reviewer, who chose 512 state values).**
CNRM-0 to CNRM-1 handed the memory a key and its value together. Question: does the static resonant
record keep its advantage when a sequence model has to form the pairs itself, on the associative
recall task of B24 (tokens k v SEP ..., query at the end)?
- **Model:** the two-GRU model G2 of B6 (GRU writer, GRU reader, pair features, decoder), with its
  gated vector memory replaced by `TraceMemory` (`memory.kind`): at every token $z \leftarrow z +
  g_t\,e^{i\theta(c^w_t)} u(c^w_t)$ with one write gate $g_t$ per token, and the read
  $r = z\,e^{-i\theta_r(c^r_t)}$ goes to the decoder; the reader's phases come from the reader's
  features. No rotation, no damping (CNRM-1).
- **Arms** (seeds 0-14): **G2** (gated memory, 64 values, 243 307 parameters); **G2R512** resonant,
  512 values (334 252); **G2P512** real product, 512 (367 532); and, because the reviewer also asks
  for comparable parameter counts, which 512 values do not give, **G2R128** (235 180) and **G2P128**
  (243 500). References from B22/B24 on the same evaluation sequences: WK0, stand-alone GRU,
  Transformer.
- **Protocol** as B24: learning rate per arm from {0.0003, 0.001, 0.003, 0.01} on seeds 100-102 by
  in-distribution P8/G10; G2 is tuned too and its stored B6 runs are used if 0.003 is chosen;
  evaluation with `experiments/eval_matrix.py` (4096 sequences per cell and seed).
- **Primary** (reviewer): model accuracy at P8/G10, **G2R512 - G2**; success if the lower end of
  the 95% interval is above +0.03; an interval inside ±0.03 means no practical advantage.
- **Secondary:** G2R128 - G2 (the parameter-matched comparison); each product arm against G2 and
  against its resonant counterpart; P16/G10, P8/G50 and the held-out cells; the gap to WK0 and to
  the Transformer (0.984 at P8/G10).
- Seen before: 100-step smoke runs for parameter counts and timing only (about 0.1-0.15 s per
  step). Driver `outputs/c2_run.py`, analysis `outputs/c2_analysis.py`.

**Result, CNRM-2** (`outputs/expB_assoc_c2*`, `outputs/c2/`, `outputs/c2_analysis.txt`; 60 tuning
and 60 final runs, none failed; every checkpoint reproduces its stored accuracy exactly). Run note:
the first launch with 24 processes was stopped by the system for low memory (about 0.9 GB per
process, 31 GB RAM) before any run had finished; relaunched with 12 processes. Rates: G2 0.003 (its
stored B6 runs are used), G2R512 0.0003, G2P512 0.001, G2R128 0.0003, G2P128 0.001. Model accuracy,
mean of 15 seeds, 4096 sequences per cell (references from B22 and B24, same sequences):

| model | parameters | P8/G10 | P16/G10 | P8/G50 | held-out P8/G10 | held-out P2/G10 |
|---|---|---|---|---|---|---|
| G2, gated memory | 243 307 | 0.575 | 0.340 | 0.549 | 0.008 | 0.289 |
| **G2R512, resonant** | 334 252 | **0.999** | **0.894** | 0.643 | **0.952** | **0.999** |
| G2R128, resonant | 235 180 | 0.983 | 0.735 | 0.598 | 0.833 | 0.997 |
| G2P512, real product | 367 532 | 0.923 | 0.729 | 0.921 | 0.286 | 0.845 |
| G2P128, real product | 243 500 | 0.852 | 0.616 | 0.852 | 0.197 | 0.754 |
| WK0 (B7) | 245 325 | 0.687 | 0.419 | 0.615 | 0.063 | 0.521 |
| stand-alone GRU (B24) | 246 523 | 0.557 | 0.310 | 0.556 | 0.004 | 0.240 |
| Transformer (B24) | 255 019 | 0.984 | 0.448 | 0.845 | 0.940 | 0.981 |

Primary: **G2R512 - G2 at P8/G10 +0.424 [+0.412, +0.435], 15/15**; the lower end is far above
+0.03: success. Parameter-matched: **G2R128 - G2 +0.408 [+0.396, +0.420], 15/15**. Secondary:
G2R512 - G2 at P16/G10 +0.554, held-out P8/G10 +0.945, held-out P2/G10 +0.710, P8/G50 +0.094
[+0.039, +0.149]. Product arms against G2: +0.348 (512) and +0.277 (128) at P8/G10, 15/15.
Resonant against product: P8/G10 +0.076 [+0.068, +0.084] and +0.131; P16/G10 +0.165 and +0.119;
held-out P8/G10 +0.666 [+0.621, +0.711] and +0.636; **P8/G50 -0.279 [-0.334, -0.223] and -0.254,
0/15**. G2R512 against the Transformer: P8/G10 +0.015 [+0.001, +0.029]; **P16/G10 +0.446 [+0.391,
+0.500], 15/15**; held-out P8/G10 +0.012 [-0.028, +0.052]; held-out P2/G10 +0.019 [-0.007,
+0.044]; **P8/G50 -0.202 [-0.274, -0.131]**.

Reading:
- With the resonant record as its memory, the two-GRU model solves the task at the trained
  condition (0.999; 0.983 at matched parameters), where the same model with the gated vector
  memory has 0.575. This is the largest effect in the project.
- It answers unseen key-value combinations (0.95-1.00), which no recurrent model here did before
  (all at or below chance for 8 pairs), and it extrapolates to twice the trained number of pairs
  (0.894) where the Transformer does not (0.448, outside its trained positions). At the trained
  condition and on held-out combinations it equals the Transformer of B24.
- The gain is a memory with built-in binding: the real product memory brings most of it at the
  trained condition (0.923). The phase code adds to it at more pairs and above all on unseen
  combinations (0.952 against 0.286).
- Its weak point is a longer gap: at 50 distractors (trained: up to 10) the resonant model falls to
  0.643, below the product memory (0.921) and the Transformer (0.845). This fits the sharp
  addressing of CNRM-0: the reader's phases must match those used at the write, and they drift when
  the reader runs through an untrained number of distractors; the trace also keeps receiving gated
  writes during the gap. Not diagnosed further here.
- Cost: 0.15-0.23 s per training step in the queue (two threads), about as G2 with a larger
  memory; not measured alone.
- Limits: one synthetic task; the references WK0, GRU and Transformer were not retuned for this
  comparison (B24 rates); the oscillator transport is not part of this model: the resonance is in
  the record, as the owner's idea states, not in the transport.

**Pre-registration: CNRM-3, the resonant record on temporal XOR (2026-12-22 night; design by the
external reviewer after CNRM-2).** Question: is the gain of CNRM-2 specific to associative recall,
or does the resonant record help on a second kind of memory problem? Temporal XOR (spec §12.4:
two bits separated by distractors, answer at the end) needs two bits held over time and no
key-value binding.
- **Arms**, seeds 0-14, on the B9 protocol (`configs/xor_curriculum.yaml`: gap curriculum 8 / 16 /
  32, 3000 steps, batch 64): **G2** (gated memory; its stored B9 runs are used if its rate stays
  0.003), **G2R128** (resonant, matched parameters), **G2P128** (real product). The reviewer chose
  the parameter-matched size.
- Learning rate per arm from {0.0003, 0.001, 0.003, 0.01} on seeds 100-102 by the mean accuracy
  over the equal-gap cells 32-256; final evaluation as B9 (512 sequences per cell and seed).
- **Validity** (as B9): an arm must have mean accuracy of at least 0.95 at gap 32 (the trained
  maximum); otherwise its comparison beyond is reported but not interpreted.
- **Primary** (reviewer): accuracy at the longest test gap, 256 (eight times the trained maximum),
  **G2R128 - G2**; success if the lower end of the 95% interval is above +0.03. Success -> the
  resonant record helps on a second kind of memory problem; otherwise CNRM-2 stays a strong but so
  far specialised result.
- **Secondary:** the same at gaps 64-192 and the unequal-gap cells; G2P128 against G2 and against
  G2R128.
- Expectation stated before the run: B9 found G2 at 0.58-0.69 for gaps 128-256 with wide
  intervals (±0.18 at 128); and CNRM-2 found the resonant model weaker at a gap beyond the trained
  one. Driver `outputs/c3_run.py`, analysis `outputs/c3_analysis.py`; 12 processes.

**Result, CNRM-3** (`outputs/expB2_xor_c3*`, `outputs/c3/tuning.json`, `outputs/c3_analysis.txt`;
36 tuning and 30 final runs, none failed). Rates: G2 0.003 (its stored B9 runs are used), G2R128
0.0003, G2P128 0.01; the tuning means differ little and vary a lot between the three seeds.
Accuracy, mean of 15 seeds (chance 0.5):

| arm | gap 32 | 64 | 96 | 128 | 192 | 256 | unequal gaps |
|---|---|---|---|---|---|---|---|
| G2, gated memory | 1.000 | 0.908 | 0.751 | 0.689 | 0.620 | 0.577 | 1.000 / 0.983 / 0.988 |
| G2R128, resonant | 1.000 | 1.000 | 0.889 | 0.712 | 0.588 | 0.536 | 1.000 / 1.000 / 1.000 |
| G2P128, real product | 0.969 | 0.920 | 0.854 | 0.802 | 0.750 | 0.730 | 0.965 / 0.958 / 0.966 |

Validity holds for all three (G2P128: 14 of 15 seeds learn). Primary, gap 256: **G2R128 - G2
-0.041 [-0.133, +0.052], 5/15: not a success.** Secondary: G2R128 - G2 at gap 64 +0.092 [+0.020,
+0.163], at 96 +0.138 [-0.011, +0.287], at 128 +0.023, at 192 -0.032; G2P128 - G2 at gap 256 +0.154
[+0.002, +0.305]; G2R128 - G2P128 at gap 256 -0.194 [-0.344, -0.045].

Reading:
- The gain of CNRM-2 does not carry over to temporal XOR at long gaps: at eight times the trained
  gap the resonant model is at chance like the gated one. By the pre-registered reading CNRM-2
  stays a strong result that is so far specific to key-value binding.
- Up to three times the trained gap the resonant model is the most accurate (1.000 at 64, 0.889 at
  96) and it is exact on the unequal-gap cells; beyond that it falls faster than the product
  memory, the same weakness as at the long gap in CNRM-2.
- The real product memory holds up best at long gaps (0.730 at 256), with a wide spread over seeds
  (0.29 to 1.00) and one seed that does not learn.
- Temporal XOR does not ask for what the resonant record adds (binding a key to a value); it asks
  for holding two bits across many tokens, which depends on what is written during the gap.

**Pre-registration: CNRM-4, why the resonant model weakens at a long gap (2026-12-22 night, no
training; proposed after CNRM-3 and adopted by the external reviewer as the last step of the
night).** On the stored CNRM-2 checkpoints G2R512 and G2P512 (15 seeds each), associative recall
with 8 pairs, gap 10 (trained) and gap 50 (`experiments/trace_gap_diag.py`):
1. *Write-off:* the memory's write gate is set to 0 at the gap tokens, nothing else changes
   (second variant: also at the QUERY and query-key tokens).
2. *Reader drift:* the same pairs and query are run with gap 10 and with 40 more distractors; the
   read code at the ANSWER token is compared (resonant: mean cosine of the phase difference per
   resonator; product: cosine of the two read codes).
3. The same on G2P512 as control. Also the mean write gate at SEP, key/value and gap tokens.
**Primary:** accuracy at gap 50 with the write-off minus intact, G2R512, paired over seeds; a
recovery if the lower end of the 95% interval is above +0.03. Reading (reviewer): a large recovery
-> writes during the gap damage the record; no recovery with a large phase drift -> the problem is
addressing at the read; neither -> another cause. The write-off is a diagnostic and can also
remove useful writes. Seen before: a one-batch test of the script on two tuning-seed checkpoints
(64 sequences: no change of accuracy under the write-off; read-code agreement 0.65 resonant, 1.00
product).

**Result, CNRM-4** (`outputs/c4/`, `outputs/c4_analysis.txt`; 30 checkpoints, 4096 sequences per
cell; intact accuracy at gap 50 equals the CNRM-2 value in every checkpoint).

| | G2R512 resonant | G2P512 real product |
|---|---|---|
| accuracy, gap 10 intact | 0.999 | 0.923 |
| accuracy, gap 50 intact | 0.643 | 0.921 |
| gap 50, write gate 0 in the gap | 0.658 | 0.922 |
| mean write gate at SEP / key, value / gap tokens | 0.939 / 0.331 / 0.186 | 0.995 / 0.200 / 0.273 |
| read-code agreement, gap 10 against gap 50 | 0.605 | 1.000 |

Primary: accuracy at gap 50 with the write-off minus intact, G2R512, **+0.015 [+0.011, +0.020],
14/15**: below +0.03, no recovery. Reader drift: the phases with which the reader demodulates agree
only 0.605 between gap 10 and gap 50 for the same pairs and query (1 = same phases, 0 =
unrelated); the product memory's read code agrees 1.000. Across the 15 resonant seeds the drift
predicts the loss: correlation of agreement with the accuracy drop from gap 10 to gap 50, -0.80.

Reading (pre-registered cases): no recovery with a large phase drift: **the weakness is
addressing at the read, not damage to the record.** The pairs are still in the trace; after an
untrained number of distractors the reader's state has moved, the phases it derives from that
state have moved with it, and a phase code tolerates little of that (CNRM-0: sharp addressing).
The product memory reads with a code that does not move at all over the same gap, which is why it
holds up at long gaps (CNRM-2, CNRM-3) and why it separates similar keys badly. The writes during
the gap are small in effect although their gates sum to more than the writes at the separators.
A remedy would have to make the read phases independent of how long the reader has been running
(not tried).

**Pre-registration: CNRM-5, the resonant model trained on longer gaps (2026-12-22 night).** After
CNRM-4 the reviewer advised to stop for the night and to build the next experiment on the
diagnosis rather than on a quick repair. The owner's instruction for the window is that the
machine must not stand idle, so one more run is made; it is a measurement that follows from the
diagnosis, not a change of the model. Question: is the reader's phase drift a matter of the gaps
seen in training, and does a model trained on longer gaps extrapolate further?
- **Arm:** G2R128 (resonant, parameter-matched, as CNRM-2), trained with gaps 0-50 instead of 0-10
  (`configs/assoc_gap50.yaml`), everything else as CNRM-2; learning rate from the same four on
  seeds 100-102 by P8/G50; seeds 0-14; evaluation on the B22 sequences. Reference, paired by seed:
  G2R128 of CNRM-2 (trained with gaps 0-10).
- **Primary:** accuracy at P8/G50, trained 0-50 minus trained 0-10 (0.598); the weakness is a
  matter of training if the lower end of the 95% interval is above +0.03.
- **Secondary:** P8/G10 and P16/G10 must not fall by more than 0.03 (the price of the wider
  training); P8/G100 from the run's own final evaluation (512 sequences per seed): does the model
  extrapolate to twice its new training range, or does the drift return; held-out cells.
- Limits: one arm, no product-memory control at this training range (time); the result cannot
  show that the drift is removed in principle, only whether it follows the training range.

**Result, CNRM-5** (`outputs/expB_assoc_c5*`, `outputs/c5/`, `outputs/c5_analysis.txt`; 12 tuning
and 15 final runs, none failed; every checkpoint reproduces its stored accuracy). Rate 0.0003.
G2R128, mean of 15 seeds, on the B22 sequences:

| trained with gaps | P8/G10 | P16/G10 | P8/G50 | held-out P8/G10 | held-out P2/G10 | P8/G100 | P16/G100 |
|---|---|---|---|---|---|---|---|
| 0-10 (CNRM-2) | 0.983 | 0.735 | 0.598 | 0.833 | 0.997 | - | - |
| 0-50 (CNRM-5) | 0.985 | 0.802 | 0.982 | 0.893 | 1.000 | 0.681 | 0.387 |

(Gap 100 from the runs' own final evaluation, 512 sequences per seed.) Primary: **P8/G50 +0.383
[+0.335, +0.432], 15/15**: the weakness at gap 50 is a matter of the gaps seen in training.
Secondary: no price at the trained condition (P8/G10 +0.002 [-0.002, +0.005]); P16/G10 +0.067
[+0.044, +0.090]; held-out P8/G10 +0.059 [+0.023, +0.096].

Reading: with gaps up to 50 in training the reader's phases are stable over that range and the
model answers at 0.98; the wider training also helps with more pairs and unseen combinations. At
twice the new range the loss returns (0.681 at gap 100): the model learns to keep its read phases
steady over the gaps it has seen, it does not become independent of the gap. The diagnosis of
CNRM-4 stands; a structural remedy is still open. (The Transformer of B24 has 0.845 at P8/G50 with
gaps 0-10 in training; it was not retrained with gaps 0-50, so the two are not compared there.)

**Summary of the night of 2026-12-21/22 (CNRM-0 to CNRM-5).** The owner's idea, a record through
resonance, was tested as a memory for the first time. (1) As a pure memory a static resonant trace
(key = phases, value = amplitudes, pairs superposed) holds bound key-value pairs where a plain
vector memory and the model's gated memory of the same state size do not (CNRM-0); the gain is
multiplicative binding, which a real-valued product memory has too, and the phase code uses a
larger state better (0.99 at 16 pairs with 512 values, product 0.83; CNRM-0c) and can be trained to
combine tolerance of an imprecise cue with separation of similar keys (CNRM-0b). (2) Letting the
resonators turn after a write adds the age of a record and costs retrieval (CNRM-1, not a
success). (3) As the memory of a recurrent sequence model the resonant record turns the two-GRU
model from 0.575 into 0.999 on associative recall (0.983 at matched parameters), level with the
Transformer at the trained condition and on unseen combinations and far ahead with twice the
trained pairs (CNRM-2). (4) The gain did not carry over to temporal XOR at long gaps (CNRM-3). (5)
Its weak point, a gap beyond the trained one, is the reader's phases drifting, not damage to the
record (CNRM-4), and it follows the training range (CNRM-5). Not shown: anything beyond synthetic
key-value recall; a comparison with a retuned Transformer on equal training ranges; a memory that
is smaller than the list of pairs it stores (CNRM-0c). The oscillator transport of B5-B25 plays no
part in these models: the resonance is in the record.

**Proposed next, not started (owner decision): CNRM-6, stable phase addressing.** The reviewer's
proposal after CNRM-5: take the write and read phases from one shared encoder of the key itself,
$\theta = f(\text{key embedding})$ on both sides, instead of from the GRU states, so that the
address no longer moves with the reader's state; arms G2R128 (as now) and G2R128-S (stable
addressing), both trained with gaps 0-50; primary G2R128-S - G2R128 at P8/G100, success if the
lower end of the 95% interval is above +0.03 with no loss above 0.03 at gaps 10 and 50; phase
agreement between gaps 10, 50 and 100 to be measured. Open design point to settle before any
pre-registration: in the token stream the pair is written at SEP, two tokens after its key, and
the query key is one token before ANSWER, so "the key embedding" is not the current token on either
side; a phase encoder of a token embedding either needs the positions of the keys (task knowledge
given to the model) or a learned selection of which earlier token addresses the write.

**Review of the CNRM branch (2026-12-22, no training).** The code was read again
(`src/chordnet/cnrm.py`, `TraceMemory` in `src/chordnet/memory.py`, `experiments/cnrm0.py`,
`experiments/trace_gap_diag.py`); the test suite passes (149). No defect was found that changes a
reported number. What the review confirms and what it limits:

- *Confirmed.* Arms were tuned on the same grid and seeds; the parameter-matched arm (G2R128,
  235k) keeps the result (0.983 against 0.575 at P8/G10, 15/15 seeds); `MemoryConfig` refuses
  memory modes other than `full` for the trace memories, so no ablation mode was silently ignored.
- *Size of the phase effect.* Most of the gain over G2 comes from a multiplicative, key-addressed
  record of any kind (product 0.852 at 128, 0.923 at 512). The phase record adds on top of that:
  +0.13 at P8/G10 at equal size, and most on held-out key-value combinations (0.833 against 0.197
  at 128). At the long gap the product record is the better one (0.852 against 0.598 at 128).
- *Prior art.* The resonant trace is complex-valued holographic binding with learned encoders.
  Named from memory, not re-read in this session: holographic reduced representations (Plate),
  Associative LSTM (Danihelka et al., 2016), fast weights (Ba et al., 2016). A recurrent model with
  a complex superposition memory that beats a plain recurrent model on associative retrieval is
  therefore an expected result, not a new one. A literature check is owed before any public claim.
- *Literature check (2026-12-22, web search, eight queries; abstracts and one paper body, not a
  full survey).* (1) Associative LSTM (Danihelka et al., ICML 2016, arXiv 1602.03032): an LSTM with
  a complex-valued key-value memory, binding by element-wise complex multiplication (phases add),
  superposed pairs, plus redundant permuted copies to lower retrieval noise. This is the mechanism
  of `TraceMemory(resonant)`; the copies are a noise remedy this project has not tried. (2) Fast
  weights (Ba et al., NeurIPS 2016, arXiv 1610.06258): an outer-product memory with decay, tested
  on an associative retrieval task of the same kind as ours. (3) TPR-RNN and Fast Weight Memory
  (Schlag and Schmidhuber 2018; Schlag, Munkhdalai and Schmidhuber, ICLR 2021): learned
  multiplicative key-value memories beside an RNN. (4) Phase-Associative Memory (Vishwakarma and
  Agostino, arXiv 2604.05030, 2026): a complex-valued recurrent language model with a matrix state
  of outer products and decay; perplexity 30.0 against 27.1 for a matched Transformer on
  WikiText-103, single run; its authors report that the vector (holographic) state was tried and
  was worse, which they attribute to superposition capacity. (5) Vector-symbolic literature
  (FHRR, Plate): capacity of a superposition grows about linearly with dimension, in line with
  CNRM-0c. (6) Phasor attractor memories (Frady and Sommer, TPAM) use phase as the code of a
  pattern. **Not found in this search:** a learned memory in which stored traces rotate at learned
  frequencies so that the elapsed time since a write can be read from the trace (CNRM-1). Two
  queries do not establish absence; rotary position encodings rotate by token position, a related
  idea on the attention side. Conclusion: CNRM-0, 0b, 0c and 2 reproduce known results with our
  own controls; the only candidate for a new contribution in this branch is time in the record.
- *Scope.* One synthetic task. No transfer to temporal XOR (CNRM-3). The record does not compress
  (CNRM-0c). The long-gap weakness follows the trained range (CNRM-5). The oscillator transport
  takes no part: the best model is two GRUs with a phasor memory.
- *What would make the branch worth more.* A property the known holographic memories do not have
  and that comes from the oscillator view: use of time evolution (CNRM-1 gave age but cost
  accuracy), or a task that is not built around key-value retrieval.

**Pre-registration: CNRM-7, time in the record without the cost to retrieval (2026-12-22; owner:
one targeted attempt, then stop).** CNRM-1: turning resonators give the age of a record (+0.844)
and cost retrieval (-0.096 at 16 pairs). Reason on paper: the matching pair arrives as
$u(v) e^{i\omega a}$ with the age $a$ unknown to the read-out, so the value amplitude is turned by
an unknown angle per resonator. The literature check found the static record in earlier work and
did not find a record that carries time; this is the one candidate for a contribution of the branch.
- **Arms**, 512 state values, seeds 0-14, `configs/cnrm1.yaml` unchanged (episodes, cells, age
  output as CNRM-1):
  **MD512 derotated**: the rotating trace of CNRM-1 with a two-stage read. Stage 1 gives the age
  output from the turned read. Stage 2 turns the read back by the predicted age distribution,
  $r' = r \sum_a p(a) e^{-i\omega a}$, and the same read-out network gives the value from $r'$. No
  new parameters; with the right age $r'$ is the static read.
  **MS512 split** (control): 128 static and 128 turning resonators, one read. A record beside a
  clock: shows what is reached without turning the record back, at half the static capacity.
  **References, stored CNRM-1 runs, same seeds and config:** MR512 static, MT512 rotating.
- Learning rate per new arm on seeds 100-102 from {0.0003, 0.001, 0.003, 0.01} by value accuracy at
  16 pairs, as CNRM-1.
- **Primary (two conditions, both at 16 pairs, gap 8):** value accuracy **MD512 - MR512** with the
  95% interval above -0.03 (retrieval not paid for), and age accuracy **MD512 - MR512** with the
  interval above +0.5 (the age is kept; CNRM-1 had +0.844). The same two conditions are reported
  for MS512.
- **Secondary:** value accuracy with an overwritten key (static ceiling 0.5; turning back by the
  later age puts the later value in phase, so a gain is possible here and only here can time improve
  retrieval itself); MD512 - MT512 and MD512 - MS512 in every cell; gaps 0, 16 and the untrained
  32; noisy query, similar keys, 32 pairs.
- **Readings fixed in advance.** MD512 meets both conditions: time can be carried in the record
  without the retrieval cost; next step is the owner's decision. Only MS512 meets them: time is
  available only as a separate clock beside the record, which is not a property of the record; the
  direction closes. Neither: the direction closes. In the last two cases the CNRM branch stops and
  is recorded as a replication of known results with its own controls. No further mechanism is
  added to rescue a failed arm.
- **Compute:** GPU (owner: keep the processor free), 4 processes. Pilot (rotating arm, 300 steps,
  batch 256): 3.2 s on the GPU, 6.5 s on the CPU with 2 threads; accuracies agree to the third
  decimal. 24 tuning and 30 final runs.

**Result, CNRM-7** (`outputs/cnrm0_c7*`, `outputs/c7_analysis.txt`; 24 tuning and 30 final runs on
the GPU, no failed run; chosen rates MD512 0.001, MS512 0.003; paired with the stored CNRM-1 runs
on seeds 0-14).

| 16 pairs, gap 8 | value | age | overwritten key, 2 pairs | overwritten key, 8 pairs |
|---|---|---|---|---|
| MR512 static (CNRM-1) | 0.992 | 0.062 | 0.502 | 0.501 |
| MT512 rotating (CNRM-1) | 0.896 | 0.906 | 0.502 | 0.504 |
| MS512 split | 0.945 | 0.763 | 0.500 | 0.502 |
| MD512 derotated | 0.930 | 0.898 | 0.956 | 0.666 |

- **Primary: not met.** Value accuracy MD512 - MR512 = -0.062 [-0.071, -0.053], 0/15 seeds: below
  the -0.03 margin. Age accuracy +0.836 [+0.828, +0.845]: met. MS512: value -0.047
  [-0.060, -0.033], not met; age +0.701, met. By the reading fixed in advance neither arm carries
  time without the retrieval cost, and the direction closes.
- **What the two-stage read changed.** Against the rotating record it takes back about a third of
  the cost (MD512 - MT512 +0.034 [+0.021, +0.047], 15/15) and keeps the age (-0.008). The split bank
  is slightly better on value (MD512 - MS512 -0.015 [-0.027, -0.003]) and clearly worse on age
  (+0.135 for MD512).
- **Secondary, overwritten key: a large effect, and the only place where time improves retrieval.**
  With the queried key written twice MD512 returns the later value in 0.956 of episodes at 2 pairs
  and 0.666 at 8 pairs; the static record, the rotating record with a one-stage read and the split
  bank all stay at 0.50, the ceiling of a record without order (MD512 - MR512 +0.455
  [+0.406, +0.503] and +0.165 [+0.140, +0.191], 15/15 seeds each). The age alone does not give this:
  MT512 and MS512 know the age of the later write (0.954, 0.812 at 2 pairs) and still answer 0.50.
  Turning the record back by the predicted age puts the later value in phase and leaves the earlier
  one out of phase.
- **Costs that remain.** Above the trained range the derotated read is worse than every other arm:
  32 pairs 0.272 (MR512 0.835), gap 32 0.001 (the age classes for that gap were never trained, so
  the read is turned back by a wrong age). Noisy query -0.166 against the static record.
- **Limits.** The overwrite gain is a secondary cell, so it is an observation to be tested, not a
  confirmed result of this experiment. Episode level only: key and value are handed to the memory
  together, the age is supervised, and one write is one time step. Timing per step is not
  comparable between the arms (new arms on the GPU, references on the CPU).
- **Status.** The pre-registered rule says the direction closes and the branch stops. The overwrite
  result was not anticipated in size and is put to the owner before the rule is applied.

**Pre-registration: CNRM-8, is "the later write wins" more than fading? (2026-12-22; design by the
external reviewer after CNRM-7, the control was also the author's own proposal).** The CNRM-7 rule
is applied: carrying time without the retrieval cost is not shown, and that direction is closed.
CNRM-8 asks a different question and adds no mechanism to the failed arm. *Deviation, stated
openly:* the CNRM-7 pre-registration said the branch stops; the owner allowed a few more rounds on
2026-12-22 and the reviewer asked for exactly one confirmation, so this one round is run and the
stop rule moves to its end. The overwrite effect of CNRM-7 was a secondary cell; here it is primary.
- **Known alternative.** A memory whose records fade favours the later write without any rotation
  (fast weights with decay, Ba et al. 2016). If fading does the same, the rotating record has shown
  no function of its own.
- **Arms**, 512 state values, seeds 0-14, `configs/cnrm1.yaml` unchanged. **MK512 decaying** (new):
  the static resonant trace in which a pair written $a$ steps before the read arrives with weight
  $e^{-\lambda_n a}$, $\lambda_n \ge 0$ learned per resonator, start log-spaced 0.001-0.3 (time
  constants 3-1000 steps, the range of the starting periods of the rotating arm). **MD512
  derotated** and **MR512 static**: stored runs of CNRM-7 and CNRM-1, same seeds and config.
- Learning rate of MK512 on seeds 100-102 by value accuracy at 16 pairs, the rule every arm of
  this config was tuned by. Sensitivity check, reported: the overwritten-key accuracy of MK512 at
  each of the four rates on the tuning seeds.
- **Primary:** value accuracy with an overwritten key at 8 pairs, **MD512 - MK512**; rotation with
  derotation does more than fading if the lower end of the 95% interval is above +0.03.
- **Secondary:** the same at 2 pairs; value accuracy at 16 pairs against MR512 for both (which arm
  pays less for retrieval); age accuracy; 32 pairs, gaps 0, 16, 32, noisy query, similar keys.
- **Readings fixed in advance.** Met: the derotated record recovers the later value beyond what
  fading gives; the next step (a sequence model, a literature search on this specific effect) is
  the owner's decision. Not met: fading, a known mechanism, does as well or better; time in the
  record has no demonstrated function of its own and the CNRM branch stops as a replication.
- **Compute:** GPU, 4 processes at idle priority; 12 tuning and 15 final runs.

**Result, CNRM-8** (`outputs/cnrm0_c8*`, `outputs/c8_analysis.txt`; 12 tuning and 15 final runs on
the GPU, no failed run; MK512 rate 0.001; paired on seeds 0-14 with the stored MD512 and MR512).

| gap 8 | value, 16 pairs | value, 32 pairs | age, 16 pairs | overwritten key, 2 pairs | overwritten key, 8 pairs |
|---|---|---|---|---|---|
| MR512 static | 0.992 | 0.835 | 0.062 | 0.502 | 0.501 |
| MK512 decaying | 0.974 | 0.748 | 0.117 | 0.652 | 0.627 |
| MD512 derotated | 0.930 | 0.272 | 0.898 | 0.956 | 0.666 |

- **Primary: not met.** Overwritten key at 8 pairs, MD512 - MK512 = +0.039 [+0.013, +0.065], 12/15
  seeds: above zero, lower end below the +0.03 margin. Fading alone lifts the static record from
  0.501 to 0.627 (+0.127 [+0.122, +0.131]).
- **Sensitivity check weakens even that difference.** MK512 was tuned on plain retrieval. On the
  tuning seeds its overwritten-key accuracy at 8 pairs rises with the rate: 0.61, 0.64, 0.69, 0.72
  at 0.0003, 0.001, 0.003, 0.01. At the two higher rates the fading record is above the 0.666 of
  MD512 (three seeds per rate, other seeds than the final ones, so no interval).
- **Secondary, 2 pairs: the derotated read is far ahead.** 0.956 against 0.652 (+0.304
  [+0.259, +0.349], 15/15); the best fading rate on the tuning seeds gives 0.73. With few records
  the later value is recovered almost always; with 8 pairs the advantage over fading is gone.
- **Cost.** The fading record pays much less for plain retrieval: -0.018 at 16 pairs and -0.087
  at 32 pairs against the static record, where the derotated read pays -0.062 and -0.563; it
  keeps working at the untrained gap 32 (0.931 against 0.001) and with a noisy query (0.693
  against 0.526). It does not give the age (0.117 against 0.898).
- **Reading, as fixed in advance.** Not met: a known mechanism, fading, gives "the later write
  wins" about as well at 8 pairs and at a far lower cost. What the rotating record has of its own
  is the age of a record and the later value when there are few records. Neither removes the
  retrieval cost. By the rule the CNRM branch stops and is recorded as a replication of known
  results with its own controls, plus two observations (age readout; later value at 2 pairs).
  The decision is the owner's.
- **Limits.** Episode level, supervised age, one write per step; one fading form (exponential, per
  resonator); the 2-pair result is a secondary cell.

**Pre-registration: CNRM-9, the later value when the two writes are close (2026-12-22; owner: one
more round on the remaining lead).** CNRM-8 left one observation: with 2 pairs the derotated read
returns the later value in 0.956 of episodes, fading in 0.652. With 2 pairs the two writes of the
key are adjacent, with 8 pairs they are on average further apart, so the number of records and the
distance between the two writes were mixed. Hypothesis: a phase separates two writes one step apart;
fading needs a decay strong enough to tell them apart, which also wipes older records.
- **Arms**, 512 state values, seeds 0-14: **MD512 derotated**, **MK512 decaying**, both retrained.
  Training is unchanged from CNRM-1 (`configs/cnrm9.yaml`; the training batches are bit-identical,
  checked by a hash); only evaluation cells are added.
- **Tuning made fair to the control.** Both arms choose their learning rate on seeds 100-102 by
  the primary cell (overwritten key, 2 pairs), not by plain retrieval as in CNRM-7 and CNRM-8,
  where the control turned out to be mistuned for this cell.
- **Cells added:** overwritten key at 2, 3, 4, 8 pairs; at 8 pairs with the two writes 1, 2, 4, 7
  writes apart (new generator option, tested).
- **Primary:** overwritten key at 2 pairs, **MD512 - MK512**, confirmed if the lower end of the 95%
  interval is above +0.03.
- **Secondary:** the same difference against the distance of the two writes at 8 pairs (the
  hypothesis predicts a gain at distance 1 that shrinks with distance), at 3 and 4 pairs, and the
  cost of each arm in plain retrieval at 16 pairs when tuned this way.
- **Readings fixed in advance.** Primary met and the gain at 8 pairs is at distance 1: the rotating
  record resolves the order of close writes where fading does not; one confirmed property of its
  own, with its retrieval cost stated beside it. Primary not met: fading does this too once tuned
  for it, and nothing of the rotating record remains beyond the age readout. In both cases the
  CNRM branch ends with this round; a further step needs a new decision of the owner.
- **Compute:** GPU, 4 processes at idle priority; 24 tuning and 30 final runs.

**Result, CNRM-9** (`outputs/cnrm0_c9*`, `outputs/c9_analysis.txt`; 24 tuning and 30 final runs on
the GPU, no failed run; rates chosen on the primary cell: MD512 0.0003, MK512 0.003).

| overwritten key, later value returned | 2 pairs | 3 pairs | 4 pairs | 8 pairs | 8 pairs, writes 1 apart | 2 apart | 4 apart | 7 apart |
|---|---|---|---|---|---|---|---|---|
| MD512 derotated | 0.933 | 0.800 | 0.713 | 0.626 | 0.603 | 0.631 | 0.610 | 0.593 |
| MK512 decaying | 0.731 | 0.699 | 0.685 | 0.684 | 0.587 | 0.663 | 0.802 | 0.934 |
| MD512 - MK512 | +0.202 | +0.101 | +0.028 | -0.058 | +0.015 | -0.033 | -0.192 | -0.341 |

- **Primary: met.** 2 pairs, MD512 - MK512 = +0.202 [+0.134, +0.270], 13/15 seeds, with the
  control tuned on this cell. Two MD512 seeds stayed near 0.63 (seeds 8 and 13); the other
  thirteen are at 0.89-1.00.
- **The hypothesis about the mechanism is refuted.** The gain was predicted to come from close
  writes. At 8 pairs with the two writes adjacent there is no gain (+0.015 [-0.003, +0.034]), and
  the further apart the writes, the more fading wins (-0.192 at 4 apart, -0.341 at 7 apart: 0.934
  against 0.593). The derotated read does not use the distance at all (0.59-0.63 at every
  distance). So the advantage follows the number of records in the memory, not the closeness of
  the writes: +0.202, +0.101, +0.028, -0.058 at 2, 3, 4, 8 pairs.
- **Reading.** The pre-registered reading "primary met and the gain at 8 pairs is at distance 1"
  holds only in its first half. What is confirmed: with two or three records in the memory the
  derotated read returns the later value more often than a fading record. From four records on
  there is no advantage, and from eight on fading is better; fading is also better in plain
  retrieval in every cell (16 pairs -0.069 [-0.083, -0.055]; 32 pairs -0.390). Likely reason, not
  tested: the age of the queried pair must be read from a trace in which both writes and all other
  pairs are superposed, and that estimate fails as records are added, while fading needs no
  estimate.
- **Close of the CNRM branch (rule of this pre-registration).** Summary of the branch: the static
  resonant record works and is the mechanism of earlier work; time in the record gives an age
  readout (0.86-0.90 at 16 pairs) and the later value when the memory holds two or three records,
  at a retrieval cost that no tested read removed (-0.062 at best); a static record with fading is
  the better memory in every other cell. No advantage over known associative memories is shown
  in the tested tasks, sizes and protocols; this is not evidence that none can exist.
  The branch ends here; any further step needs a new decision of the owner.
- **Limits.** Episode level, supervised age, one fading form, one rotating read; MD512 was tuned on
  the 2-pair cell here, which lowered its plain retrieval against CNRM-7 (0.890 against 0.930).

**W0: wave record under noise (side project Wavy, 2026-12-22).** After the close of the CNRM
branch the owner asked one more question on the record itself: does a record kept as a wave hold
more under noise than a plain vector of the same size. It was pre-registered and run as a
separate small project, now kept in [`wavy/`](../wavy) of this repository (governing text:
`wavy/docs/WAVY.md`, numbers: `wavy/results/w0.txt`). Pure simulation, no training: 512 real
numbers, 16-symbol values, white noise at 20 to -10 dB, one-step read, 4000 records per cell.
Reliable capacity (accuracy at least 0.99), bits per real dimension, phase record against a
plain slot vector: 0.188 against 1.000 at 20 dB, 0.188 against 0.500 at 10 dB, 0.125 against
0.375 at 5 dB, 0.094 against 0.125 at 0 dB, equal at -5 and -10 dB (0.047, 0.016). A frequency
division record is between the two and never above the vector. The primary reading (a wave
record above the vector at one or more noise levels) is not met. The phase record is limited by
the crosstalk of its own pairs: it stops at 16 pairs however clean the channel is. A real-valued
sign record gives the same capacity as the phase record at every noise level, so the complex
form adds nothing. Superposition is above a vector cut in advance for 64 pairs only at -5 and
-10 dB, and the real-valued record shows the same. By its stopping rule the direction is closed.
Deviation: the pre-registration commit of that project was made a few minutes after the run
(git identity error on the first attempt); text and code were written before the run.

**Close of the project (owner decision, 2026-12-22).** The project ends here. Findings, each
within the tested tasks, sizes and protocols:

1. *Computation through coupled resonant oscillators: no support.* Coupling and resonance never
   added a measurable gain ($\kappa = 0$ matched the full model on marked recall, associative
   recall, temporal XOR and the phase-locking signal task B25).
2. *The oscillator bank is a good writer into a memory, not a store.* In the same pipeline it
   beats a GRU cell on associative recall (P8 +0.104, 15/15) only together with the memory;
   without the memory it falls far below (-0.355). The gain comes from balanced per-mode drive
   scaling and one learned gain (a normalisation property), and from a write that keeps the
   key-value conjunction (probe +0.262). A supervised GRU writer recovers 87% of that gap.
3. *Not a competitor to attention.* ChordNet is a better recurrent model than a plain GRU on
   associative recall (P16 +0.109) and far behind a causal Transformer at the trained condition
   (0.687 against 0.984), at lower speed. On temporal XOR the early advantage at long gaps was a
   readout effect and vanished under curriculum training.
4. *The resonant record works and is known.* As the memory of a sequence model it lifts
   associative recall from 0.575 to 0.999 and equals the Transformer there. Most of the gain
   comes from any multiplicative key-addressed record; the phase form is the mechanism of the
   Associative LSTM (2016). The oscillators take no part in it.
5. *Time in the record: a narrow effect.* A rotating record gives the age of a record and the
   later of two values with two or three records, at a retrieval cost no tested read removed;
   a static record with learned fading is better everywhere else.
6. *Wave record under noise: no advantage* (W0 above).

What stands as a contribution: a set of controlled negative results on oscillatory computation,
a mechanism-level account of why an oscillator transport writes better into a gated memory, and
an independent replication of phasor associative memory with its own controls. Not tested:
real radio or audio data, language modelling (Phase 4), scaling (Phase 5).



Outcome A of the Phase 3.x decision rules: GRU (with or without memory) and the causal
Transformer solve the task at every delay including the untrained 1000, converge in more
seeds, and train 3-20x faster per token. ChordNet does not show an advantage on this
task. ChordNet is clearly better than the linear oscillator SSM (with identical memory),
so its nonlinear core matters relative to linear oscillatory transport. Removing coupling
and resonance ($\kappa = 0$) changes nothing measurable (differences within seed SD):
on this task resonant routing contributes no measured benefit. The B12 pass criterion
is not met.

Linear probes on the Phase 2d checkpoints (`outputs/phase2d_linear_probe_*`, probe fitted
per delay, held-out test set): the key is linearly decodable from $m$ at @200 with
0.921 (interference 0) and 0.870 (interference 4), above the model's own accuracy (0.721,
0.805); at @500, 0.558 and 0.424 versus 0.223 and 0.263. From $[\hat x, \hat v]$ it is at
chance at every delay. The model loses less information in $m$ than its accuracy suggests:
at untrained delays the readout, not storage, fails first (hypothesis: $m$ drifts with
delay out of the region the decoder was trained on; to be tested by cross-delay probes).
Cross-delay probes (fitted at @100, tested at longer delays;
`outputs/phase2d_linear_probe_transfer_*`), from $m$: @200 0.865 (interference 0) and
0.850 (interference 4); @500 0.230 and 0.277. Reading: at @200 a linear readout trained
at the trained delay still beats the model by 0.13 / 0.05, so the model's own readout
loses information that $m$ still carries in a delay-stable form; at @500 the delay-100
probe drops to the model's level (0.223 / 0.263) while a per-delay probe reaches
0.558 / 0.424, so $m$ both drifts and loses part of the key by @500.

Next per the decision rules (outcome A): no Pulse/Chord/CNRM implementation; locate
the oscillator contribution with targeted ablations (`pair_features.features` none / amplitude
running) and representation diagnostics; formulate a new hypothesis before changing the
architecture or task.

**Next experiments (2026-12-14, outcome A; agreed with the external reviewer):**
(1) pair-feature ablations `pair_features.features` none / amplitude, memory full,
seeds 0-4 (what makes ChordNet better than the oscillator SSM); (2) Experiment B
capacity test (§12.1): 1-16 stored pairs, gaps 10/50, in-distribution and held-out
combinations, ChordNet full and $\kappa=0$, GRU with and without memory, Transformer,
oscillator SSM with memory, seeds 0-2, identical sequences; (3) GRU without memory under
interference 4 with 25 more seeds (bimodal convergence, diagnostic only). If ChordNet
wins on (2) but $\kappa=0$ matches it, the advantage is attributed to another component,
not to resonant coupling. No architecture change before these results.

**GRU without memory, interference 4, seeds 5-29** (`outputs/phase2_marked_recall_p3x_gru_bimodal_*`):
@100 accuracy 1.00 in 9 seeds, chance level in 13, intermediate in 3 (0.22, 0.80, 0.89);
with seeds 0-4, 11/30 converged. Converging seeds first pass 0.9 at steps 750-1250, so the
pattern is a long plateau escaped within the 1500-step budget only sometimes, not two
fixed end states; the intermediate seeds were still rising. ChordNet with memory
converged in 4/5 under the same budget.

Pass criterion (B12): full ChordNet shows a reproducible, statistically convincing
advantage over the matched oscillator SSM/LRU baseline on predefined tasks, or a
clearly measured other advantage (robustness, associative-recall capacity, scaling).

#### Phase 3.y -- Pulse -> Chord -> CNRM research branch (proposed)

Sources: `docs/archive/ChordNet_CNRM_ChordNet_Resonant_Memory_v0.1.md` and
`docs/archive/ChordNet_Claude_Research_Brief_Pulse_Chord_CNRM_v0.1.md` (non-normative).
Order, each step gated on the previous one: (1) Phase 2d and Phase 3.x complete;
(2) a separate proposal for a minimum viable **Pulse** (primitive dynamic signal,
state transition or relation; no variable assumed mandatory) and **Chord**
(composite interaction pattern: transient, attractor, distributed or relational);
(3) a small experiment testing whether interaction-pattern representations beat
matched vector representations; (4) only then CNRM as below. Every proposed
mechanism states definition, hypothesis, simpler alternative explanation,
falsifying experiment, baseline, ablation, metrics and failure criterion.
CHL (Chord Language) is a machine-native representation whose format follows from
the representation model; no glyph or textual grammar work before that. Pulse, Chord
and CNRM are not renamings of the current oscillator, the pair-feature map (§5) or $m$ (§6).

##### CNRM (ChordNet Resonant Memory)

Source: `docs/archive/ChordNet_CNRM_ChordNet_Resonant_Memory_v0.1.md` (concept v0.1,
non-normative). Status: **hypothesis, not part of the contract.** The `SelectiveMemory`
module (§6) is not changed; the current model stays the control architecture.

- Idea: store a memory trace as a distributed resonant pattern across many oscillators
  (frequency, phase, amplitude, state evolution, coupling), not one frequency per item.
  Musical notes and intervals are a metaphor only; frequencies stay continuous and learned.
- Hypotheses H1-H6: address-free distributed storage; retrieval from partial excitation;
  coupling separates competing traces; phase adds discriminative information; several
  plasticity time constants; gain over both $x, v$ and $m$. None is assumed true.
- Gate: starts only after Phase 2d (state-ablation controls) and the Phase 3.x
  SSM/LRU control group are complete and reported.
- Staged plan, one mechanism per step, each with its own ablation:
  CNRM-0 representation control (existing $m$ vs. a plain vector memory of equal
  capacity vs. a static oscillator-bank representation); CNRM-1 amplitude / phase /
  both / with state evolution; CNRM-2 fixed vs. learned static vs. dynamic coupling;
  CNRM-3 selective plasticity with protection of old traces; CNRM-4 time constants
  and consolidation.
- Tasks: the Phase 2 marked-key task (compatibility) and the Phase 3 multi-pair
  key-value recall, partial queries, controlled key similarity, capacity growth,
  retention under new writes. Metrics include false retrieval for absent keys,
  calibration, per-seed variance, parameters, FLOPs where possible, tok/s, peak VRAM.
- Advancement: reproducible paired gain over a matched baseline on multi-pair
  key-value recall, measured capacity and interference, stability, acceptable compute,
  and an ablation that names the causing mechanism. If CNRM does not beat a plain
  vector memory at matched parameters and compute, it is dropped (C10, P§4).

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
├── docs/           CHORDNET.md (this document, normative); evidence, changelog, archive (non-normative)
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

---

# Part B. Conflict register

Recorded 2026-12-12 under P§7 and C§4. Status `open` means it awaits an owner decision;
Part S is unchanged until then.

| ID | Source | Conflict or gap in Part S | Proposed resolution | Status |
|---|---|---|---|---|
| B1 | P Principle 5 | Frequency cap and damping are not designed together: at $\omega h = 1.6$ a mode is unstable for $\zeta > 0.225$, and $\zeta$ is unbounded (§4.7, Appendix A.1). | Cap $\zeta$, or derive $\omega_{\max}$ jointly with $\zeta_{\max}$ from the Jury condition, or rely on runtime checks. | open |
| B2 | P Principle 7; C Exp. 1 | Missing independent ablations: no resonance ($R$ = const), fixed vs dynamic coupling (static gate or $\kappa = 0$), fixed (untrained) frequencies, "frequency only" chord features (the chord has A and P, no frequency feature). | Resonance, coupling, phase and memory ablations now required in §14 Phase 3.x; fixed frequencies and "frequency only" still open. | partly decided |
| B3 | P Stage C; C Exp. 2 | Phase 2 delayed recall (delays 5/20/50) does not discriminate memory: `full` and `disabled` both reach accuracy 1.000. Memory is not yet validated. | Record as a preserved negative result; extend Phase 2 with longer delays (200/500/1000) and distractor interference (C Exp. 2). Phase 2c (5 seeds): memory criterion met with interference 4, not without interference (oscillator state alone sometimes retains the key). | partly resolved |
| B4 | C§4 | The architecture label is undefined. The current model has no attention, but the decoder is Linear+LayerNorm and the memory is a conventional gated vector memory. | Add `architecture_class` (`pure_chordnet` / `chordnet_conventional_readout` / `hybrid` / `baseline`) to configuration and run metadata; always report the memory-disabled result alongside. | open |
| B5 | C Exp. 1 | Experiment 1 (signal reconstruction, delayed signal prediction, sequence classification, temporal pattern discrimination) has no counterpart in §14. | Map to Phase 2 (extended) or a new phase before associative recall. | open |
| B6 | P Principle 3 | Part S does not label equations as physical model, engineering approximation or architectural abstraction. | Add a label column in §4 (e.g. damped oscillator and Laplacian = physical model; Euler-Cromer and $\omega^2$ scaling = approximation; gate and memory = abstraction). | open |
| B7 | P§3.7 | P allows directed coupling; Part S requires symmetric $K$ (needed for PSD Laplacian and the energy analysis). | Keep symmetric $K$ as the baseline constraint; directed coupling only as a later named variant. | open |
| B8 | P§3.8 | Document boundaries inside variable-length batches (masks) are not implemented. | Already planned for Phase 4 (§7). | planned |
| B9 | C§7 | Every reported experiment needs a code revision; the project is not a git repository, so `git_commit` is `null`. | `git init` and first commit. | open |
| B10 | C Exp. 4 | No autoregressive generation loop. `forward_chunk` with carried state supports it. | Phase 4. | planned |
| B11 | C§6 | Energy profile (power/energy per token) is not measured anywhere. | Add to §9.3 benchmark fields if hardware counters are available. | open |
| B12 | owner, 2026-12-12 | **Contribution of the oscillator dynamics is not isolated.** A linear damped oscillator is a state-space mode with complex eigenvalues $-\zeta\omega \pm i\omega\sqrt{1-\zeta^2}$, so ChordNet without nonlinear, dynamic coupling is close to diagonal SSMs. Compared only with GRU and Transformer, a gain could be wrongly attributed to resonance, phase features or coupling. | Mandatory oscillator SSM/LRU baseline and ablations (§14 Phase 3.x); matched parameter and compute budgets; results by sequence length, throughput and peak VRAM; no attribution to a component without ablation. Pass criterion in §14 Phase 3.x. | Phase 3.x run on marked recall: criterion not met (GRU/Transformer beat ChordNet; $\kappa=0$ ablation shows no routing benefit). Open on other tasks. |
| B13 | Research brief §3.2 | **Term "Chord" is overloaded.** The brief uses Chord for a composite interaction pattern (open definition); §5 used chord for the fixed pairwise feature map $[\hat x, \hat v, A, P]$ and projection. | Owner decision 2026-12-13: "Chord" is reserved for the research concept (§14 Phase 3.y). The §5 module is renamed **pair-feature map** (`PairFeatures`). Docs renamed now; code rename (module, class, config key `chord` -> `pair_features`, `chord_dim`, state-dict keys with a loader mapping for old checkpoints) after Phase 2d, so running checkpoints stay loadable. | done (2026-12-14): code renamed, legacy keys load |
| B14 | Research brief §9 | Brief: avoid quadratic feature construction unless the experiment requires it and its memory is measured. §5 builds $N(N-1)/2$ pair features per token. | Already conforming for current phases: upper triangle only, dense projection capped at $N \le 255$, chord parameters and peak memory logged separately (§5.2). Revisit with measured bottlenecks in Phase 5. | conforming, monitor |

# Part D. Owner decisions on direction

| Date | Decision |
|---|---|
| 2026-12-12 | **Phase 2 direction is unchanged.** First prove that the vibrational system can learn and remember (Phase 2-3, P Stages B-C). Only then attempt the ambitious goal: a small language model without attention (C Exp. 4). Success is not assumed; that is why it is worth trying. |
| 2026-12-12 | **Oscillator SSM/LRU baseline is mandatory** (B12, §14 Phase 3.x). It runs as the next controlled experiment after Phase 2b completes; the running Phase 2b experiment is not interrupted. |
| 2026-12-12 | **Precision of claims** (C10) applies to this document and all public descriptions of the project. |
| 2026-12-13 | **CNRM** (ChordNet Resonant Memory) is recorded as a separate research branch (§14 Phase 3.y), gated after Phase 2d and Phase 3.x. The existing memory module is not changed. |
| 2026-12-13 | **Phase 2 closed; Phase 3.x started** (owner: "use the next 6 h"). Reference ChordNet frozen at the Phase 2d configuration; baselines GRU, oscillator SSM, causal Transformer and ChordNet with $\kappa = 0$ on the Phase 2 task, seeds 0-4. |
| 2026-12-13 | **Naming (B13):** "Chord" = research concept (§14 Phase 3.y); the implemented §5 module = pair-feature map (`PairFeatures`), code rename after Phase 2d. |
| 2026-12-13 | **Pulse -> Chord -> CNRM** research direction and the collaborator brief are recorded (§1.1, §14 Phase 3.y). No implementation before Phase 2d and Phase 3.x; the current prototype is not refactored or reinterpreted. |
| 2026-12-21 | **After B24 and B25: memory branch.** The idea under test is a *record* through resonance, not computation through resonance. CNRM-0 starts directly; the separate Pulse/Chord step of Phase 3.y is skipped (CNRM-0 asks the same question as a memory). Coupling is left out until a resonant record shows an advantage (B25). |

# Part H. Document history

| Document | Status | Location |
|---|---|---|
| ChordNet v0.2 Implementation Specification | superseded | `docs/archive/` |
| ChordNet v0.3 Corrected Architecture Specification | superseded | `docs/archive/` |
| ChordNet v0.3.1 Sound/Vibration Research Specification (draft) | superseded by Part S | `docs/archive/...original.md` |
| ChordNet v0.3.1 Specification and Implementation Contract | merged as Part S | `docs/archive/` |
| Fundamental Research Philosophy v1.0 | merged as Part P | `docs/archive/` |
| Challenge the Conventional LLM Paradigm v1.0 | merged as Part C | `docs/archive/` |
| SSM/LRU Baseline and Docs Cleanup (2026-12-12) | merged: B12, §12.3, §13, §14 Phase 3.x, C10, Part D | `docs/archive/` |
