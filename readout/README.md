# Readout

One-night test after the close of ChordNet: when a sequence model fails at untrained lengths, does a new linear readout on the frozen model recover the answer?

Governing text and pre-registration: [docs/READOUT.md](docs/READOUT.md).

## Run

Uses the ChordNet environment. From this folder:

```
..\.venv\Scripts\python -m pytest tests
..\.venv\Scripts\python -m experiments.r0
```

The run needs a GPU, writes to `results/r0/` and resumes if stopped.

## Status

| Step | Question | State |
|---|---|---|
| R0 | Share of the length gap closed by a new linear readout: GRU, LSTM, Transformer on three tasks | pre-registered, not run |
