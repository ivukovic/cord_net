"""Recurrent state lifecycle (spec v0.3.1 §7, §15).

| field      | shape     | init           | row reset                  | chunk boundary (TBPTT) |
|------------|-----------|----------------|----------------------------|------------------------|
| x, v       | (B, N)    | 0              | 0                          | carried, detached      |
| m          | (B, d_m)  | 0              | 0                          | carried, detached      |
| x_ema      | (B, N)    | 1              | 1                          | carried, detached      |
| v_ema      | (B, N)    | 1              | 1                          | carried, detached      |
| gate_ema   | (B, N, N) | None (unalloc) | values kept, not ready     | carried, detached      |
| gate_ready | (B,) bool | False          | False                      | carried                |
| g*         | as above  | as x, v, *_ema, gate_* | as x, v, *_ema, gate_* | as above        |

A row with gate_ready=False takes G_{t-1} := G*_t on its next token (first_gate).
All float fields are FP32. gx, gv, gx_ema, gv_ema (and g_gate_ema, g_gate_ready for a second
oscillator bank) hold the second transport of the two-transport models (spec B5, B6) and are None
otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch


@dataclass
class State:
    x: torch.Tensor
    v: torch.Tensor
    m: torch.Tensor
    x_ema: torch.Tensor
    v_ema: torch.Tensor
    gate_ema: torch.Tensor | None
    gate_ready: torch.Tensor
    gx: torch.Tensor | None = None
    gv: torch.Tensor | None = None
    gx_ema: torch.Tensor | None = None
    gv_ema: torch.Tensor | None = None
    g_gate_ema: torch.Tensor | None = None
    g_gate_ready: torch.Tensor | None = None

    def tensors(self) -> dict[str, torch.Tensor | None]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def to(self, device: torch.device | str) -> State:
        return State(**{k: None if t is None else t.to(device) for k, t in self.tensors().items()})


def initial_state(
    batch_size: int, num_strings: int, memory_dim: int, device: torch.device | str = "cpu",
    second_transport: bool = False,
) -> State:
    z = torch.zeros(batch_size, num_strings, device=device, dtype=torch.float32)
    extra = {}
    if second_transport:
        extra = dict(gx=z.clone(), gv=z.clone(), gx_ema=torch.ones_like(z), gv_ema=torch.ones_like(z),
                     g_gate_ready=torch.zeros(batch_size, device=device, dtype=torch.bool))
    return State(
        x=z,
        v=z.clone(),
        m=torch.zeros(batch_size, memory_dim, device=device, dtype=torch.float32),
        x_ema=torch.ones_like(z),
        v_ema=torch.ones_like(z),
        gate_ema=None,
        gate_ready=torch.zeros(batch_size, device=device, dtype=torch.bool),
        **extra,
    )


def detach_state(state: State) -> State:
    """Cut gradient paths at a truncated-BPTT boundary."""
    return State(**{k: None if t is None else t.detach() for k, t in state.tensors().items()})


def reset_state(state: State, mask: torch.Tensor) -> State:
    """Reset rows where mask (B,) is True to their initial values; other rows are untouched."""
    m = mask.to(device=state.x.device, dtype=torch.bool)
    col = m.unsqueeze(-1)
    return replace(
        state,
        x=torch.where(col, 0.0, state.x),
        v=torch.where(col, 0.0, state.v),
        m=torch.where(col, 0.0, state.m),
        x_ema=torch.where(col, 1.0, state.x_ema),
        v_ema=torch.where(col, 1.0, state.v_ema),
        gate_ready=state.gate_ready & ~m,
        **({} if state.gx is None else dict(
            gx=torch.where(col, 0.0, state.gx),
            gv=torch.where(col, 0.0, state.gv),
            gx_ema=torch.where(col, 1.0, state.gx_ema),
            gv_ema=torch.where(col, 1.0, state.gv_ema),
            g_gate_ready=state.g_gate_ready & ~m,
        )),
    )
