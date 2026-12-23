# ChordNet: what was tried and what was found

A chronological account of the whole experiment, 14 to 23 December 2026. Full numbers, pre-registrations and limits are in [`CHORDNET.md`](CHORDNET.md); this text is the short version.

## The idea

Build a neural network on sound and vibration: instead of a standard hidden state, a bank of damped oscillators with learned frequencies, resonance and coupling, plus a selective memory. The owner's hypothesis was about the *record*: that information can be written and kept through resonance, the way a chord holds several notes at once.

How the work was done: every experiment was pre-registered before it ran, compared against matched baselines, repeated over 15 seeds with paired 95% intervals, and no gain was credited to a component without an ablation that removes it.

## Chronology

### 1. First model and first baselines (up to 14 December)

The oscillator model was built and tested on delayed recall: remember a marked key, answer after a delay.

- The memory does carry the key. Reset the memory before the question and accuracy falls to chance.
- A GRU and a Transformer solve the task perfectly up to delay 1000 and run 3 to 20 times faster. ChordNet is better only than a linear oscillator model.
- Switching coupling and resonance off changes nothing.

First warning: the part that gave the model its name added no measurable gain.

### 2. Where does the small advantage come from? (14 to 16 December)

On associative recall (several key-value pairs, one question), the oscillator bank beat a GRU cell placed in the same pipeline by a small, repeatable margin (+0.031 at 8 pairs). The source was traced step by step:

- Not the learned frequencies, and not resonance.
- It is the scaling of the drive per oscillator: every oscillator must respond equally strongly. With one common scale the bank falls far below the GRU cell (0.28 against 0.52).
- One learned global gain is enough. It settles at 0.15 in every seed: the default drive was about 6.7 times too strong.

With that fixed, the oscillators beat the GRU cell clearly (+0.104 at 8 pairs, 15 of 15 seeds). The cause is a normalisation property, not resonant computation.

### 3. Second task: temporal XOR (16 to 18 December)

Two bits separated by distractors; answer their XOR.

- Trained on short gaps, the oscillators held up better at longer gaps (+0.25 at four times the trained gap).
- Probes then showed that the information was not lost in either model. Where a model was near chance, a simple linear readout still read the answer from its state at 0.93 to 1.00. What failed was the output layer, trained only on short gaps.
- When both models were trained on long gaps with a curriculum, the advantage disappeared, and at four times the trained length the GRU cell was better (0.71 against 0.53).

The apparent advantage at length was a readout that stayed valid a little longer, not better storage.

### 4. Oscillators without the memory (18 to 19 December)

The memory was switched off.

- The GRU cell still learned XOR in 15 of 15 seeds. The oscillators learned in 3 of 15.
- On associative recall without memory the oscillators fell far below the GRU cell (-0.355) and missed even a single stored pair.

The oscillators do not hold the information themselves. The advantage exists only together with the memory.

### 5. Writer or reader? (20 to 21 December)

Hybrid models with two transports, one writing into the memory and one reading from it.

- The oscillators are the better writer and the worse reader. Oscillator writer with a GRU reader beats two GRU cells by +0.119 (15 of 15).
- The writer needs neither coupling nor learned frequencies.
- Why it writes better: its write keeps the conjunction of key and value. A probe reads the pair from the memory about twice as well (+0.262). The GRU has the same information in its state and loses part of it on the way into the write.
- A GRU writer can be taught most of it: an extra loss on the write recovers 87% of the gap.
- A closed-form integrator made the oscillator writer as fast as the GRU writer.

This is the one mechanism the project explained fully. It was shown on one task only; on temporal XOR the two writers did not differ.

### 6. Against real competitors (21 to 22 December)

- Associative recall, models of equal size, learning rate tuned per model: ChordNet beats a plain GRU in every cell (+0.109 at 16 pairs) and is far behind a causal Transformer at the trained condition (0.687 against 0.984). The Transformer is also faster and is the only one that answers unseen key-value pairs.
- A task made for oscillators (which two of four signal channels are harmonically phase-locked): ChordNet with coupling and resonance is not above a GRU and is 14 times slower. Coupling adds nothing again.

ChordNet is a better recurrent model than a GRU on one task. It is not a competitor to attention, and there is no support for computation through coupled resonant oscillators.

### 7. The record itself: resonant memory (22 December)

The owner's original idea was tested directly, apart from the model: store key-value pairs as a resonant trace (key as phases, value as amplitudes, all pairs superposed), and compare with other memories of the same size.

- The resonant trace stores pairs that a plain vector memory never learns to bind (0.534 against 0.178 at 16 pairs in 64 values). A real-valued multiplicative memory does as well (0.539): the gain is multiplicative binding, not phase.
- As the memory of a sequence model it lifts associative recall from 0.575 to 0.999 and equals the Transformer there.
- A literature check then showed that this is the mechanism of the Associative LSTM (2016). The result is a replication with our own controls, not a discovery. The oscillators take no part in it.
- Letting the record turn in time gives the age of a record, and the later of two values when the memory holds two or three records. It costs retrieval, and no tested read removed that cost. A static record with learned fading is better everywhere else.

The branch was closed: no advantage over known associative memories in the tested tasks.

### 8. Wave record under noise (22 December)

One open question on the record remained: radio techniques are built for noise, so does a wave record hold more under noise than a plain vector of the same size? A simulation without training (side project [`wavy/`](../wavy)).

- No, at any noise level. With little noise the plain vector holds about five times more (1.000 against 0.188 bits per dimension), because the phase record is limited by the crosstalk of its own pairs. With heavy noise all records are equal.
- A real-valued record gives the same capacity as the phase record: the complex form adds nothing.

### 9. Close, and one last test (22 to 23 December)

The project was closed on 22 December. One finding looked general enough for a last check: that a model failing at untrained lengths still holds the answer, and only its output layer fails. A literature check showed the pattern is already known for language models and for recurrent models; only its measured size across model types was missing.

A one-night test ([`readout/`](../readout)): GRU, LSTM and Transformer on three tasks, a new linear readout on the frozen model at up to eight times the trained length.

- Inconclusive by the pre-registered rule. One task was learned by no model, one was solved perfectly at every length, and on the third the models failed too little to measure.
- Where they did fail (temporal XOR), the new readout was above the model's own output in all three models (+0.039, +0.077, +0.098) and returned accuracy to 0.96 to 1.00. The direction agrees with the earlier finding; its size was not measured.

## Conclusion

The hypothesis that started the project was not confirmed. Within the tested tasks, sizes and protocols:

1. **Resonance and coupling compute nothing measurable.** Every model without them matched the full model.
2. **The oscillators are a writer, not a store.** They write key-value pairs into a memory better than a GRU cell, for a reason that is understood (a balanced drive, and a write that keeps the conjunction), and a GRU can be taught most of it.
3. **The model does not compete with attention.** Better than a plain GRU on one task, far behind a Transformer.
4. **A resonant record works, and it was already known.** Most of its gain comes from any multiplicative key-addressed record.
5. **A wave is not a better record than a vector,** neither as a memory nor under noise.
6. **Failures at length were failures of the output layer.** The most general observation of the project, already known in the literature, and not measured in size here.

What the project leaves behind:

- A set of controlled negative results on oscillatory computation, each with the ablation that shows it.
- A mechanism-level account of why an oscillator transport writes better into a gated memory.
- An independent replication of phasor associative memory with its own controls.
- A method that held throughout: pre-registration, matched baselines, 15 seeds, and stopping rules that were followed, including when they closed the owner's own idea.

Not tested: real radio or audio data, language modelling, larger scale. Nothing here is evidence about those.

The experiment ends here.
