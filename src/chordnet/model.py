"""ChordNet: per-token pipeline (spec §3)."""

from __future__ import annotations

import dataclasses

import torch
from torch import nn

from chordnet.pair_features import PairFeatures
from chordnet.config import ModelConfig
from chordnet.coupling import DynamicCoupling
from chordnet.decoder import Decoder
from chordnet.memory import SelectiveMemory, TraceMemory
from chordnet.oscillator import AmplitudeNormalizer, OscillatorBank
from chordnet.resonance import build_resonance
from chordnet.state import State, initial_state


def _rename_legacy_keys(state_dict, prefix, *args) -> None:
    """Map pre-B13 parameter names ("chord.") to "pair_features." in place."""
    old = prefix + "chord."
    for key in [k for k in state_dict if k.startswith(old)]:
        state_dict[prefix + "pair_features." + key[len(old):]] = state_dict.pop(key)


class ChordNet(nn.Module):
    """Per token t:

    1. e_t = Embed(y_t)
    2. u_t = U e_t
    3. K_t, G_t = coupling(g_t = [e_t ; x_hat_{t-1}], R(omega), G_{t-1})   once per token
    4. x, v = S Euler-Cromer substeps with fixed K_t
    5. c_t = PairFeatures(x_hat_t, v_hat_t)
    6. read_t from m_t, then m_{t+1} = write/erase(m_t)
    7. logits_t = Decoder(c_t, read_t)

    transport="gru" (Phase 3.z isolation control) replaces steps 2-4 by
    h_t = GRUCell(e_t, h_{t-1}) with h = [x ; v]; all other steps are unchanged.

    transport="osc_write" / "osc_read" (spec B5, memory path isolation) run both transports side
    by side, each with its own state and pair-feature projection. In osc_write the oscillator
    features c^osc feed the memory write path (write, erase, candidate) and the GRU-cell features
    c^gru feed the read gate and the decoder; osc_read is the reverse. The write-path transport
    reaches the output only through m.

    transport="gru_gru" / "osc_osc" (spec B6, two-transport control) have the same two-transport
    structure with two independent transports of one kind: the first writes, the second reads and
    decodes. Modules of the second transport: cell (osc_write, osc_read) or cell2 (gru_gru), and
    input_proj2, bank2, resonance2, coupling2 (osc_osc); its features: gru_pair_features.
    """

    TRANSPORTS = ("oscillator", "gru", "osc_write", "osc_read", "gru_gru", "osc_osc")
    HYBRIDS = ("osc_write", "osc_read", "gru_gru", "osc_osc")

    def __init__(self, cfg: ModelConfig, transport: str = "oscillator"):
        super().__init__()
        if transport not in self.TRANSPORTS:
            raise ValueError(f"transport must be one of {self.TRANSPORTS}, got {transport!r}")
        self.cfg = cfg
        self.transport = transport
        osc = cfg.oscillator
        # real-valued input (spec B25): a linear layer takes the place of the embedding table
        self.embed = (nn.Embedding(cfg.vocab_size, cfg.embed_dim) if cfg.input_dim is None
                      else nn.Linear(cfg.input_dim, cfg.embed_dim))
        if transport not in ("gru", "gru_gru"):
            self.input_proj = nn.Linear(cfg.embed_dim, osc.num_strings)
            self.bank = OscillatorBank(osc)
            self.resonance = build_resonance(cfg.resonance)
            self.coupling = DynamicCoupling(osc.num_strings, cfg.coupling)
        if transport not in ("oscillator", "osc_osc"):
            self.cell = nn.GRUCell(cfg.embed_dim, 2 * osc.num_strings)
        self.normalizer = AmplitudeNormalizer(osc.amp_ema_momentum, osc.amp_eps)
        pf = cfg.pair_features
        if pf.writer_features is not None and transport not in self.HYBRIDS:
            raise ValueError("pair_features.writer_features needs a two-transport model")
        writer_pf = pf if pf.writer_features is None else dataclasses.replace(pf, features=pf.writer_features)
        # pair_features belongs to the main transport (oscillator in the hybrids); in the
        # two-transport models the write-path transport uses writer_pf (spec B10)
        self.pair_features = PairFeatures(osc.num_strings, pf if transport == "osc_read" else writer_pf)
        if transport in self.HYBRIDS:
            self.gru_pair_features = PairFeatures(osc.num_strings, writer_pf if transport == "osc_read" else pf)
        if transport == "gru_gru":
            self.cell2 = nn.GRUCell(cfg.embed_dim, 2 * osc.num_strings)
        if transport == "osc_osc":
            self.input_proj2 = nn.Linear(cfg.embed_dim, osc.num_strings)
            self.bank2 = OscillatorBank(osc)
            self.resonance2 = build_resonance(cfg.resonance)
            self.coupling2 = DynamicCoupling(osc.num_strings, cfg.coupling)
        # checkpoints saved before the B13 rename use the prefix "chord."
        self._register_load_state_dict_pre_hook(_rename_legacy_keys)
        memory_cls = SelectiveMemory if cfg.memory.kind == "selective" else TraceMemory
        self.memory = memory_cls(cfg.pair_features.dim, cfg.memory)
        read_dim = cfg.memory.dim if self.memory.reads else None
        self.decoder = Decoder(cfg.pair_features.dim, read_dim, cfg.decoder_dim, cfg.vocab_size)

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> State:
        device = device if device is not None else self.embed.weight.device
        return initial_state(batch_size, self.cfg.oscillator.num_strings, self.cfg.memory.dim, device,
                             second_transport=self.transport in self.HYBRIDS)

    def forward_chunk(
        self, tokens: torch.Tensor, state: State, trace: dict | None = None
    ) -> tuple[torch.Tensor, State]:
        """tokens: (B, T) int64, or (B, T, input_dim) float for real-valued input. Returns logits
        (B, T, V) and the carried state.

        trace: optional dict for diagnostics; receives the detached K_t of every token
        under "k" and the memory gate statistics (SelectiveMemory.forward).
        """
        emb = self.embed(tokens)
        hybrid = self.transport in self.HYBRIDS
        main_osc = hasattr(self, "bank")
        if hybrid:
            second_cell = self.cell2 if self.transport == "gru_gru" else getattr(self, "cell", None)
        # with kappa = 0 the bank ignores K_t, so resonance and coupling are not computed
        coupled = self.cfg.oscillator.kappa > 0
        if self.transport == "osc_osc":
            resonance2 = self.resonance2(self.bank2.omega) if coupled else None
            drive2 = self.input_proj2(emb)
        if main_osc:
            resonance = self.resonance(self.bank.omega) if coupled else None
            drive = self.input_proj(emb)
        # closed-form integrator: one affine map per token, computed once per chunk
        closed = self.cfg.oscillator.integrator == "closed_form"
        token_map = self.bank.token_map() if main_osc and closed else None
        token_map2 = self.bank2.token_map() if self.transport == "osc_osc" and closed else None
        eps = self.normalizer.eps
        x, v, x_ema, v_ema, m = state.x, state.v, state.x_ema, state.v_ema, state.m
        gate, ready = state.gate_ema, state.gate_ready
        gx, gv, gx_ema, gv_ema = state.gx, state.gv, state.gx_ema, state.gv_ema
        g_gate, g_ready = state.g_gate_ema, state.g_gate_ready
        hidden = []
        for t in range(tokens.shape[1]):
            if main_osc:
                k = None
                if coupled:
                    x_hat_prev = x / torch.sqrt(eps + x_ema)  # equals the normalizer output of token t-1
                    context = torch.cat([emb[:, t].float(), x_hat_prev], dim=-1)
                    k, gate = self.coupling(context, resonance, gate, ready)
                    if trace is not None:
                        trace.setdefault("k", []).append(k.detach())
                x, v = self.bank(x, v, drive[:, t], k, token_map)
            else:  # GRU-cell transport, also the first transport of gru_gru
                h = self.cell(emb[:, t].float(), torch.cat([x, v], dim=-1)).float()
                x, v = h.chunk(2, dim=-1)
            ready = torch.ones_like(ready)
            x_hat, x_ema = self.normalizer(x, x_ema)
            v_hat, v_ema = self.normalizer(v, v_ema)
            c = self.pair_features(x_hat, v_hat)
            if hybrid:
                if self.transport == "osc_osc":
                    k2 = None
                    if coupled:
                        gx_hat_prev = gx / torch.sqrt(eps + gx_ema)
                        k2, g_gate = self.coupling2(torch.cat([emb[:, t].float(), gx_hat_prev], dim=-1),
                                                    resonance2, g_gate, g_ready)
                    gx, gv = self.bank2(gx, gv, drive2[:, t], k2, token_map2)
                    g_ready = torch.ones_like(g_ready)
                else:
                    h = second_cell(emb[:, t].float(), torch.cat([gx, gv], dim=-1)).float()
                    gx, gv = h.chunk(2, dim=-1)
                gx_hat, gx_ema = self.normalizer(gx, gx_ema)
                gv_hat, gv_ema = self.normalizer(gv, gv_ema)
                c_gru = self.gru_pair_features(gx_hat, gv_hat)
                c_write, c_read = (c_gru, c) if self.transport == "osc_read" else (c, c_gru)
                read, m = self.memory(c_write, m, trace, c_read=c_read)
                hidden.append(self.decoder.hidden(c_read, read))
            else:
                read, m = self.memory(c, m, trace)
                hidden.append(self.decoder.hidden(c, read))
        logits = self.decoder(torch.stack(hidden, dim=1))
        return logits, State(x=x, v=v, m=m, x_ema=x_ema, v_ema=v_ema, gate_ema=gate, gate_ready=ready,
                             gx=gx, gv=gv, gx_ema=gx_ema, gv_ema=gv_ema, g_gate_ema=g_gate, g_gate_ready=g_ready)

    def num_parameters(self) -> dict[str, int]:
        counts = {name: sum(p.numel() for p in mod.parameters()) for name, mod in self.named_children()}
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
