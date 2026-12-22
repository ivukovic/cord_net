# Wavy

Does a record kept as a wave hold more information under noise than a plain vector of the same size?

Follow-up to the closed CNRM branch of ChordNet. The governing document is [docs/WAVY.md](docs/WAVY.md): every experiment is pre-registered there before it runs.

## Run

Uses the ChordNet environment (PyTorch with CUDA). From this folder:

```
..\.venv\Scripts\python -m pytest tests
..\.venv\Scripts\python -m experiments.w0_noise
```

## Status

| Step | Question | State |
|---|---|---|
| W0 | Capacity under white noise: wave records against a plain vector | done: wave record not better at any noise level; direction closed |
