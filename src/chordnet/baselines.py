"""Phase 3.x baselines (spec §14 Phase 3.x, "Baseline definitions").

Each baseline replaces only the core e_t -> c_t. Embedding, selective memory (§6),
decoder (§6.3) and the training/evaluation interface (initial_state, forward_chunk)
are shared with ChordNet so the experiment scripts run every model unchanged.

    ossm         uncoupled linear damped oscillators, exact per-token discretization
    gru          one GRU layer
    transformer  causal pre-norm Transformer with sinusoidal positions (memory disabled)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from chordnet.config import ModelConfig
from chordnet.decoder import Decoder
from chordnet.memory import SelectiveMemory
from chordnet.oscillator import _inverse_softplus, omega_from_raw, omega_to_raw

BASELINE_KINDS = ("ossm", "gru", "transformer")
ZETA_MAX_UNDERDAMPED = 0.999
PARAM_MATCH_TOLERANCE = 0.10


@dataclass
class BaselineState:
    """h: core state (complex (B, N) for ossm, (1, B, H) for gru, None for transformer); m: memory."""

    h: torch.Tensor | None
    m: torch.Tensor


class OscillatorSSMCore(nn.Module):
    """h_t = lambda * h_{t-1} + gamma * (B e_t), lambda = exp(s * Delta), s = -zeta w + i w sqrt(1 - zeta^2)."""

    def __init__(self, cfg: ModelConfig, modes: int):
        super().__init__()
        osc = cfg.oscillator
        self.osc = osc
        self.modes = modes
        lo, hi = osc.omega_token_init
        omega0 = torch.logspace(math.log10(lo), math.log10(hi), modes) / osc.token_duration
        self.omega_raw = nn.Parameter(omega_to_raw(omega0, osc.omega_min, osc.omega_max))
        zlo, zhi = osc.zeta_init
        zeta0 = zlo + (zhi - zlo) * torch.rand(modes)
        self.zeta_raw = nn.Parameter(_inverse_softplus(zeta0 - osc.zeta_min))
        self.b_re = nn.Linear(cfg.embed_dim, modes, bias=False)
        self.b_im = nn.Linear(cfg.embed_dim, modes, bias=False)
        self.readout = nn.Linear(2 * modes, cfg.pair_features.dim)

    @property
    def omega(self) -> torch.Tensor:
        return omega_from_raw(self.omega_raw, self.osc.omega_min, self.osc.omega_max)

    @property
    def zeta(self) -> torch.Tensor:
        return (F.softplus(self.zeta_raw) + self.osc.zeta_min).clamp(max=ZETA_MAX_UNDERDAMPED)

    def eigenvalues(self) -> torch.Tensor:
        w, z = self.omega, self.zeta
        s = torch.complex(-z * w, w * torch.sqrt(1 - z * z))
        return torch.exp(s * self.osc.token_duration)

    def initial(self, batch_size: int, device) -> torch.Tensor:
        return torch.zeros(batch_size, self.modes, dtype=torch.complex64, device=device)

    def forward(self, emb: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=emb.device.type, enabled=False):
            emb = emb.float()
            lam = self.eigenvalues()
            gamma = torch.sqrt((1 - lam.abs() ** 2).clamp_min(0))
            drive = gamma * torch.complex(self.b_re(emb), self.b_im(emb))  # (B, T, N)
            states = []
            for t in range(emb.shape[1]):
                h = lam * h + drive[:, t]
                states.append(h)
            hs = torch.stack(states, dim=1)
            c = self.readout(torch.cat([hs.real, hs.imag], dim=-1))
        return c, h


class GRUCore(nn.Module):
    def __init__(self, cfg: ModelConfig, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(cfg.embed_dim, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, cfg.pair_features.dim)

    def initial(self, batch_size: int, device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden, device=device)

    def forward(self, emb: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, h = self.gru(emb, h)
        return self.readout(out), h


def sinusoidal_positions(length: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
    angle = pos / torch.pow(10_000.0, i / dim)
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


class TransformerCore(nn.Module):
    def __init__(self, cfg: ModelConfig, layers: int):
        super().__init__()
        d = cfg.embed_dim
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.readout = nn.Linear(d, cfg.pair_features.dim)

    def initial(self, batch_size: int, device) -> None:
        return None

    def forward(self, emb: torch.Tensor, h: None) -> tuple[torch.Tensor, None]:
        t = emb.shape[1]
        x = emb + sinusoidal_positions(t, emb.shape[-1], emb.device)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=emb.device)
        z = self.encoder(x, mask=mask, is_causal=True)
        return self.readout(self.norm(z)), None


class BaselineModel(nn.Module):
    """Embedding -> core -> c_t -> selective memory (§6) -> decoder (§6.3)."""

    def __init__(self, cfg: ModelConfig, kind: str, size: int):
        super().__init__()
        if kind not in BASELINE_KINDS:
            raise ValueError(f"unknown baseline {kind!r}; expected one of {BASELINE_KINDS}")
        if kind == "transformer" and cfg.memory.mode != "disabled":
            raise ValueError("transformer baseline runs with memory.mode = disabled only (spec §14 Phase 3.x)")
        self.cfg, self.kind, self.size = cfg, kind, size
        self.embed = (nn.Embedding(cfg.vocab_size, cfg.embed_dim) if cfg.input_dim is None
                      else nn.Linear(cfg.input_dim, cfg.embed_dim))  # real-valued input (spec B25)
        self.core = {"ossm": OscillatorSSMCore, "gru": GRUCore, "transformer": TransformerCore}[kind](cfg, size)
        self.memory = SelectiveMemory(cfg.pair_features.dim, cfg.memory)
        read_dim = cfg.memory.dim if self.memory.reads else None
        self.decoder = Decoder(cfg.pair_features.dim, read_dim, cfg.decoder_dim, cfg.vocab_size)

    def initial_state(self, batch_size: int, device=None) -> BaselineState:
        device = device if device is not None else self.embed.weight.device
        return BaselineState(h=self.core.initial(batch_size, device),
                             m=torch.zeros(batch_size, self.cfg.memory.dim, device=device))

    def forward_chunk(self, tokens: torch.Tensor, state: BaselineState, trace: dict | None = None):
        c, h = self.core(self.embed(tokens), state.h)
        m = state.m
        if self.memory.mode == "disabled":
            hidden = self.decoder.hidden(c, None)
        else:
            steps = []
            for t in range(tokens.shape[1]):
                read, m = self.memory(c[:, t], m, trace)
                steps.append(self.decoder.hidden(c[:, t], read))
            hidden = torch.stack(steps, dim=1)
        return self.decoder(hidden), BaselineState(h=h, m=m)

    def num_parameters(self) -> dict[str, int]:
        counts = {name: sum(p.numel() for p in mod.parameters()) for name, mod in self.named_children()}
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts


def matched_size(cfg: ModelConfig, kind: str, target: int) -> tuple[int, int]:
    """Smallest-error size whose total parameter count is closest to `target` (spec: within 10%)."""
    candidates = range(1, 13) if kind == "transformer" else range(4, 1025, 4)
    best = None
    for size in candidates:
        n = sum(p.numel() for p in BaselineModel(cfg, kind, size).parameters())
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (size, n)
    size, n = best
    if abs(n - target) > PARAM_MATCH_TOLERANCE * target:
        raise ValueError(f"{kind}: closest size {size} has {n} parameters, target {target} (>10% off)")
    return size, n
