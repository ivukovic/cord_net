# Phase 1: evidence (non-normative)

The contract is `docs/CHORDNET.md` (§14 Phase 1).
This file records only what the tests measured.

Environment: Python 3.14.7, torch 2.14.1+cu130, CUDA 13.0, RTX 5070 Laptop GPU
(compute capability 12.0, 8151 MiB). Command: `.venv\Scripts\python -m pytest -v`.

## Measured by tests

- Euler-Cromer vs the analytic damped oscillator (omega=10, zeta=0.02, t=2): error < 0.05.
- Energy, fixed K, no input: below 1e-3·E0 after 200 tokens; window means decrease
  monotonically; the instantaneous value stays under 1.2·E0.
- Time-varying K: the fixed-L energy jumps when L changes, with no input.
- Static response without scaling: slowest/fastest ratio about 36 (= 6^2). With
  omega^2 scaling it is constant (tanh(u)) within 2%.
- 2000 tokens with random input and dynamic K: finite, peak |x| < 100.
- Damped Euler-Cromer spectral radius agrees with the scalar Jury condition;
  omega=319, zeta=0.3 is unstable (spec Appendix A.1).
- Bug found during testing: the gate Gram matrix ran in bf16 under autocast. It now
  runs in FP32.
