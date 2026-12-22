# Wavy

Governing document. Every experiment is pre-registered here before it runs, and its result is recorded here after.

## Question

Does a record of key-value pairs kept as a wave (phase or frequency division, several signals in one channel) hold more information under noise than a plain vector of the same size?

Background: the CNRM branch of ChordNet (`C:\workspace\cord_net`, closed at commit `4c9b534`) found no advantage of a resonant record over other key-addressed records on the tested tasks. Noise was never measured there. Radio techniques are built for noise, so this is the one open question on the record itself.

Expectation before the run: the Shannon limit is the same for every record of the same size and power, and a slot record with a matched read is the best simple read. A negative result is likely.

## W0: capacity under noise (pre-registered 2026-12-22)

No training. Pure simulation on the GPU.

**Setting.** A record is `D = 512` real numbers. It holds `K` key-value pairs. Each value is one of `M = 16` symbols (4 bits), drawn uniformly. Keys and value codes are random and known to the reader. Every record is scaled to mean square 1 per real dimension, then white Gaussian noise of standard deviation `sigma` is added per real dimension. Signal-to-noise ratio in dB is `-20 log10(sigma)`. The reader gets the noisy record and the key, and picks the symbol whose code correlates best with the read-out (one correlation, no iteration).

**Records.**

| Name | Record |
|---|---|
| `phase` | 256 complex numbers. Pair = key phasor times value phasor code, all pairs summed. Read = multiply by the conjugate key. This is the resonant record of CNRM. |
| `frequency` | A real signal of 512 samples. Each key owns a block of `floor(255 / K)` frequency bins; the value is a phasor code on that block. Read = Fourier transform, then the block. |
| `bipolar` | 512 real numbers. Pair = random ±1 key times ±1 value code, all pairs summed. Real counterpart of `phase`. |
| `slots` | 512 real numbers cut into `K` slots of `floor(512 / K)` numbers. The value is a random unit code in its slot. The plain vector. |
| `slots64` | As `slots`, but always cut for 64 pairs (8 numbers per slot), whatever `K` is. Cannot hold more than 64 pairs. |

**Grid.** `K` in 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256. Signal-to-noise ratio in 20, 10, 5, 0, -5, -10 dB. 4000 records per cell; every pair in a record is queried. Fixed seeds.

**Measure.** Symbol accuracy per cell. Reliable capacity `C99` = the largest `K` on the grid with accuracy at least 0.99 at that `K` and at every smaller `K`, given as bits per real dimension (`4 K / 512`). The Shannon limit `0.5 log2(1 + 1/sigma^2)` is printed for reference.

**Primary reading.** The wave record is better if `phase` or `frequency` has a higher `C99` than `slots` at one or more noise levels.

**Secondary readings.**
- `phase` against `bipolar`: does the complex form of the superposed record matter.
- `phase` against `slots64`: does superposition help when the number of pairs is not known in advance.

**Stopping rule.** If the primary reading is not met at any noise level, the direction "wave as a better record under noise" is closed. A secondary reading that is met is recorded as such and does not reopen the primary.

**Limits known in advance.** One alphabet size, one record size, white noise only, one-step read. `frequency` and `slots` differ only by an orthogonal transform and by the value code, so they should come out close.

### W0 result (2026-12-22)

Run on the GPU, `results/w0.json` and `results/w0.txt`. Deviation from the protocol: the pre-registration commit `9f4f443` was made a few minutes after the run, because the first commit failed on a missing git identity. The text and the code were written before the run and were not changed.

`C99`, bits per real dimension:

| SNR dB | phase | frequency | bipolar | slots | slots64 | Shannon |
|---|---|---|---|---|---|---|
| 20 | 0.188 | 0.750 | 0.188 | 1.000 | 0.500 | 3.329 |
| 10 | 0.188 | 0.375 | 0.188 | 0.500 | 0.500 | 1.730 |
| 5 | 0.125 | 0.250 | 0.125 | 0.375 | 0.250 | 1.029 |
| 0 | 0.094 | 0.125 | 0.094 | 0.125 | 0.094 | 0.500 |
| -5 | 0.047 | 0.047 | 0.047 | 0.047 | 0.031 | 0.198 |
| -10 | 0.016 | 0.016 | 0.016 | 0.016 | 0.008 | 0.069 |

**Primary reading: not met.** Neither `phase` nor `frequency` is above `slots` at any noise level. With little noise the plain vector holds about five times more than the phase record (1.000 against 0.188), because the phase record is limited by the crosstalk of its own pairs: it stops at 16 pairs however clean the channel is. With heavy noise (-5 and -10 dB) all records are equal on this grid.

**Secondary readings.**
- `phase` against `bipolar`: within 0.006 in every cell, and the same `C99` at every noise level. The complex form adds nothing.
- `phase` against `slots64`: `phase` is above at -5 and -10 dB (0.047 against 0.031, 0.016 against 0.008), equal at 0 dB, below from 5 dB up. `bipolar` shows the same, so this is an effect of spreading each pair over the whole record, not of the wave form. The likely cause is the code: 16 random codes in 8 numbers are poorly separated. Not tested further.

`frequency` is below `slots` at 20 to 5 dB. The two differ by an orthogonal transform and by the value code (phasor code on fewer complex bins against a random real code), so this difference is the code, as expected in advance.

**Decision.** By the stopping rule the direction "wave as a better record under noise" is closed. Scope: one record size (512), one alphabet (16 symbols), white noise, one-step read. No record came near the Shannon limit; the best record sits between 0.23 and 0.36 of it, which is a property of the simple read and the random codes, the same for all.
