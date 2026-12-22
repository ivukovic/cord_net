"""Selective persistent memory with write, erase and read gates (spec §6)."""

from __future__ import annotations

import torch
from torch import nn

from chordnet.config import MemoryConfig

# Initial erase-gate bias: sigmoid(-3) ~ 0.047, so memory retains ~0.95 per token at init.
# With bias 0 (erase 0.5) memory would forget half per token before any learning.
ERASE_BIAS_INIT = -3.0


class SelectiveMemory(nn.Module):
    """Gates read z = [c_t ; m_t].

    w = sigmoid(W_w z), erase = sigmoid(W_e z), cand = tanh(W_m z), r = sigmoid(W_r z)
    m_{t+1} = M * tanh((m_t * (1 - erase) + eta * w * cand) / M)
    read_t  = r * m_t   (memory before this token's write; the write is visible next token)

    Modes: full, disabled (no read, no update), no_read, no_write (w=0), no_erase (erase=0).

    c_read (spec B5): when given, the read gate sees [c_read ; m_t] instead of [c_t ; m_t];
    write, erase and candidate keep c_t.
    """

    def __init__(self, rep_dim: int, cfg: MemoryConfig):
        super().__init__()
        self.mode = cfg.mode
        self.bound = cfg.bound
        self.write_scale = cfg.write_scale
        self.write_input_gain = cfg.write_input_gain
        z_dim = rep_dim + cfg.dim
        self.write_gate = nn.Linear(z_dim, cfg.dim)
        self.erase_gate = nn.Linear(z_dim, cfg.dim)
        self.candidate = nn.Linear(z_dim, cfg.dim)
        self.read_gate = nn.Linear(z_dim, cfg.dim)
        nn.init.constant_(self.erase_gate.bias, ERASE_BIAS_INIT)

    @property
    def reads(self) -> bool:
        return self.mode not in ("disabled", "no_read")

    def forward(
        self, c: torch.Tensor, m: torch.Tensor, trace: dict | None = None, c_read: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return (read vector or None, next memory). m stays FP32.

        trace: optional dict; per call appends detached batch means of the gates
        (write, erase, read; inactive gates recorded as 0) and the saturation
        fraction |m_next| > 0.95 M (spec §6.4).
        """
        if self.mode == "disabled":
            return None, m
        z_read = torch.cat([(c if c_read is None else c_read).float(), m], dim=-1)
        z = torch.cat([self.write_input_gain * c.float(), m], dim=-1)  # gain only on the write path
        read = torch.sigmoid(self.read_gate(z_read)).float() * m if self.reads else None
        cand = torch.tanh(self.candidate(z)).float()
        with torch.autocast(device_type=m.device.type, enabled=False):
            kept = m if self.mode == "no_erase" else m * (1.0 - torch.sigmoid(self.erase_gate(z).float()))
            if self.mode == "no_write":
                written = kept
            else:
                written = kept + self.write_scale * torch.sigmoid(self.write_gate(z).float()) * cand
            m_next = self.bound * torch.tanh(written / self.bound)
        if trace is not None:
            with torch.no_grad():
                zero = torch.zeros((), device=m.device)
                w = zero if self.mode == "no_write" else torch.sigmoid(self.write_gate(z).float()).mean()
                e = zero if self.mode == "no_erase" else torch.sigmoid(self.erase_gate(z).float()).mean()
                r = torch.sigmoid(self.read_gate(z_read).float()).mean() if self.reads else zero
                sat = (m_next.abs() > 0.95 * self.bound).float().mean()
                for key, val in (("write", w), ("erase", e), ("read", r), ("saturation", sat)):
                    trace.setdefault(key, []).append(val)
                if self.reads:  # per-row mean read gate, for per-example analysis
                    trace.setdefault("read_rows", []).append(torch.sigmoid(self.read_gate(z_read).float()).mean(-1))
        return read, m_next


class TraceMemory(nn.Module):
    """Superposition memory with built-in binding (spec CNRM-2); same interface as SelectiveMemory.

    resonant: the state is dim / 2 complex resonator amplitudes z, kept as [Re z ; Im z]. A token
    writes z <- z + g exp(i theta(c)) u(c), with theta, Re u, Im u linear in the write features c and
    g = sigmoid(w c) one write gate per token. Reading demodulates with the reader's phases,
    r = z exp(-i theta_r(c_read)), and returns [Re r ; Im r]: what was written under matching phases
    adds up, the rest arrives with unrelated phases. No time evolution, no erase, no bound.
    product: the real-valued counterpart, m <- m + g a(c) * b(c), read m * a_r(c_read).
    As in SelectiveMemory the read sees the state before this token's write.
    """

    def __init__(self, rep_dim: int, cfg: MemoryConfig):
        super().__init__()
        self.kind, self.mode, self.dim = cfg.kind, cfg.mode, cfg.dim
        n = cfg.dim // 2 if cfg.kind == "resonant" else cfg.dim
        if cfg.kind == "resonant":
            self.phase, self.amp_re, self.amp_im = (nn.Linear(rep_dim, n) for _ in range(3))
        else:
            self.key_code, self.value_code = nn.Linear(rep_dim, n), nn.Linear(rep_dim, n)
        self.read_code = nn.Linear(rep_dim, n)  # resonant: the reader's phases; product: the reader's key code
        self.token_gate = nn.Linear(rep_dim, 1)

    reads = True

    def forward(
        self, c: torch.Tensor, m: torch.Tensor, trace: dict | None = None, c_read: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = c.float()
        c_read = c if c_read is None else c_read.float()
        gate = torch.sigmoid(self.token_gate(c))
        if trace is not None:
            trace.setdefault("write", []).append(gate.detach().mean())
        if self.kind == "product":
            return m * self.read_code(c_read), m + gate * self.key_code(c) * self.value_code(c)
        n = self.dim // 2
        z = torch.complex(m[:, :n], m[:, n:])
        theta_r, theta = self.read_code(c_read), self.phase(c)
        r = z * torch.polar(torch.ones_like(theta_r), -theta_r)
        z = z + gate * torch.polar(torch.ones_like(theta), theta) * torch.complex(self.amp_re(c), self.amp_im(c))
        return torch.cat([r.real, r.imag], dim=-1), torch.cat([z.real, z.imag], dim=-1)
