# ChordNet – Challenge the Conventional LLM Paradigm
## Research Ambition and Experimental Strategy

**Version:** 1.0  
**Date:** 2026-12-12  
**Status:** Strategic research direction  
**Guiding principle:** Intelligence Through Vibration

---

## 1. The ambition

ChordNet aims to challenge the dominant computational paradigm used by modern large language models (LLMs).

The goal is not merely to build a Transformer variant with oscillator-inspired components. The goal is to investigate whether a fundamentally different computational substrate—based on vibration, frequency, amplitude, phase, resonance, interference, dynamic coupling, and persistent state—can learn useful representations, memory, prediction, and eventually language.

The project should be ambitious in its research questions and strict in its evidence.

**We are not trying to make a slightly different LLM. We are testing whether language intelligence can emerge from a different computational architecture.**

This is a research ambition, not a claim that ChordNet currently matches or surpasses existing LLMs.

## 2. What exactly are we challenging?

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

## 3. Core research questions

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

## 4. Do not copy the Transformer inside the oscillator model

A critical project rule:

Do not quietly reintroduce conventional attention, Transformer blocks, or a large conventional sequence model as the actual computational engine while keeping oscillators as a decorative front end.

Hybrid models are allowed as explicit research baselines or later experiments, but they must be labeled honestly:
- pure ChordNet;
- ChordNet with conventional readout;
- Transformer baseline;
- hybrid Transformer–ChordNet.

The pure architecture must be evaluated independently.

## 5. Experimental ladder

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

## 6. What would count as a meaningful breakthrough?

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

## 7. Research discipline

The following rules are mandatory:

- Do not claim that ChordNet is better than Transformers without direct evidence.
- Do not claim that a component is responsible for a result without ablation.
- Do not compare perplexity across incompatible tokenizers or datasets.
- Report parameter count and compute, not just model size.
- Record failed runs and numerical instability.
- Keep the pure ChordNet result separate from hybrid results.
- Preserve the exact configuration, seed, code revision, and hardware for every reported experiment.
- Do not scale before the small model has passed mathematical and learning tests.

## 8. Immediate next steps

The current implementation work should continue in sequence:

1. Complete Phase 1 mathematical and numerical validation.
2. Complete Phase 2 minimal learning experiments.
3. Implement and evaluate associative recall.
4. Establish GRU and small Transformer baselines.
5. Test sequence modeling with a small corpus.
6. Only then begin a pure ChordNet language-model experiment.

The strategic ambition does not justify skipping validation. A failed mathematical foundation would invalidate later language-model results.

## 9. Project declaration

**ChordNet is an attempt to challenge the conventional LLM paradigm by investigating intelligence through vibration.**

We will test whether information can be represented, mixed, remembered, and transformed through interacting vibrational states rather than relying on the standard Transformer computational recipe.

We do not assume that this approach will win. We intend to find out.

**Build a different computational system. Measure what it can do. Let the evidence decide.**
