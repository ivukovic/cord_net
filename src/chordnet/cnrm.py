"""CNRM-0: memories of equal state size on key-value episodes (spec §14 Phase 3.y, CNRM-0).

An episode writes P pairs (key: random unit vector, value: one of V classes) into a memory and then
asks for the value stored under a query key, or "none" when the key was never written. No sequence
model is involved: the memory gets key and value of a pair together, so only storing and
retrieving is tested.

Memories (state of STATE_DIM real numbers, except the reference):
    resonant   static oscillator-bank trace. A key sets a phase per resonator, a value a complex
               amplitude; a pair is written as their product and pairs superpose:
               z = sum_p exp(i theta(k_p)) * u(v_p). Reading demodulates with the query's phases,
               r = z * exp(-i theta(q)): the matching pair adds up in phase, the others arrive with
               unrelated phases. No time evolution (that is CNRM-1).
    rotating   the resonant trace with time evolution (CNRM-1): resonator n turns at a learned
               frequency omega_n, so a pair written "age" steps before the read arrives as
               exp(i theta(k)) u(v) exp(i omega age). Rotation only, no damping.
    derotated  the rotating trace with a two-stage read (CNRM-7): the age output is computed first, the
               read is turned back by the predicted age, r' = r * sum_a p(a) exp(-i omega a), and the
               value is read from r' by the same read-out. With the right age r' is the static read.
    split      half of the resonators static, half rotating (CNRM-7 control): a record beside a clock.
    decaying   the static resonant trace with learned fading (CNRM-8 control): a pair written "age"
               steps before the read arrives with weight exp(-lambda_n age), lambda_n >= 0 learned
               per resonator. No rotation: a later write is stronger, not differently phased.
    product    real-valued counterpart of the resonant trace: m = sum_p a(k_p) * b(v_p), read as
               m * a(q), a and b linear. Multiplicative binding without phases: separates "a
               resonant (phase) record helps" from "any multiplicative binding helps".
    vector     plain vector memory: m = sum_p g(k_p, v_p), g a one-hidden-layer network.
    gated      the existing SelectiveMemory (spec §6), written pair by pair.
    attention  reference, not bounded: keeps every pair and reads by dot-product attention.
All share the key projection, the value embedding and the read-out network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from chordnet.config import MemoryConfig
from chordnet.memory import SelectiveMemory

KINDS = ("resonant", "rotating", "derotated", "split", "decaying", "product", "vector", "gated", "attention")
TURNING = ("rotating", "derotated", "split")  # resonant traces whose resonators turn after a write
STATE_DIM = 64
EMBED_DIM = 64
VECTOR_HIDDEN = 214  # gives the vector memory the write-path parameter count of the gated memory


class EpisodeModel(nn.Module):
    def __init__(self, kind: str, key_dim: int, num_values: int, state_dim: int = STATE_DIM,
                 age_classes: int | None = None):
        """state_dim: real numbers in the memory state (resonant: state_dim / 2 resonators); CNRM-0c varies it.
        age_classes: with a number, a second output predicts how many steps ago the queried pair was written (CNRM-1)."""
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if state_dim % 2:
            raise ValueError("state_dim must be even (a resonator holds two real numbers)")
        self.kind, self.state_dim = kind, state_dim
        d, s = EMBED_DIM, state_dim
        self.key_proj = nn.Linear(key_dim, d)
        self.value_embed = nn.Embedding(num_values, d)
        if kind == "derotated" and not age_classes:
            raise ValueError("the derotated read needs the age output (age_classes)")
        if kind in ("resonant", "decaying", *TURNING):
            if kind == "decaying":  # time constants from about 3 to 1000 steps at the start (the range of the periods below)
                rate = torch.logspace(math.log10(0.001), math.log10(0.3), s // 2)
                self.decay_raw = nn.Parameter(torch.log(torch.expm1(rate)))  # lambda = softplus(decay_raw)
            if kind in TURNING:  # one write = one time step; periods from about 2 to 300 steps at the start
                turning = s // 4 if kind == "split" else s // 2
                self.omega = nn.Parameter(torch.logspace(math.log10(0.02), math.log10(3.0), turning))
            self.phase = nn.Linear(d, s // 2)
            self.amp_re = nn.Linear(d, s // 2)
            self.amp_im = nn.Linear(d, s // 2)
        elif kind == "product":
            self.key_code = nn.Linear(d, s)
            self.value_code = nn.Linear(d, s)
        elif kind == "vector":
            self.code = nn.Sequential(nn.Linear(2 * d, VECTOR_HIDDEN), nn.Tanh(), nn.Linear(VECTOR_HIDDEN, s))
        elif kind == "gated":
            self.write_in = nn.Linear(2 * d, d)
            self.memory = SelectiveMemory(d, MemoryConfig(dim=s, bound=2.0, write_scale=0.5, mode="full"))
        else:
            self.att_key = nn.Linear(d, d)
            s = d  # the attention read is a mixture of value embeddings
        self.read_norm = nn.LayerNorm(s)
        self.trunk = nn.Sequential(nn.Linear(d + s, 128), nn.ReLU())
        self.head = nn.Linear(128, num_values + 1)  # +1: "none"
        self.age_head = nn.Linear(128, age_classes) if age_classes else None

    def read(self, k: torch.Tensor, v: torch.Tensor, q: torch.Tensor, gap: int = 0) -> torch.Tensor:
        """k, v: (B, P, d) projected keys and value embeddings; q: (B, d); gap: steps between the last
        write and the read. Returns the read vector (B, state_dim)."""
        if self.kind in ("resonant", "decaying", *TURNING):
            theta = self.phase(k)
            weight = 1.0
            if self.kind == "decaying":
                pairs = k.shape[1]
                age = gap + pairs - torch.arange(pairs, device=k.device, dtype=theta.dtype)
                weight = torch.exp(-F.softplus(self.decay_raw) * age[:, None])
            if self.kind in TURNING:  # pair p of P was written gap + P - p steps before the read
                pairs = k.shape[1]
                age = gap + pairs - torch.arange(pairs, device=k.device, dtype=theta.dtype)
                theta = theta + self._omega() * age[:, None]
            trace = (torch.polar(torch.ones_like(theta), theta)
                     * torch.complex(self.amp_re(v), self.amp_im(v)) * weight).sum(1)
            theta_q = self.phase(q)
            r = trace * torch.polar(torch.ones_like(theta_q), -theta_q)
            return torch.cat([r.real, r.imag], dim=-1)
        if self.kind == "product":
            return (self.key_code(k) * self.value_code(v)).sum(1) * self.key_code(q)
        if self.kind == "vector":
            return self.code(torch.cat([k, v], dim=-1)).sum(1)
        if self.kind == "gated":
            m = torch.zeros(k.shape[0], self.state_dim, device=k.device)
            for p in range(k.shape[1]):
                _, m = self.memory(self.write_in(torch.cat([k[:, p], v[:, p]], dim=-1)), m)
            read, _ = self.memory(q, m)  # read gate sees [q ; m]; the write of this call is discarded
            return read
        scores = (self.att_key(k) @ self.att_key(q).unsqueeze(-1)).squeeze(-1) / math.sqrt(EMBED_DIM)
        return (F.softmax(scores, dim=1).unsqueeze(-1) * v).sum(1)

    def _omega(self) -> torch.Tensor:
        """Frequency per resonator; split: the first half of the resonators does not turn."""
        if self.kind != "split":
            return self.omega
        return torch.cat([torch.zeros_like(self.omega), self.omega])

    def derotate(self, read: torch.Tensor, age_probs: torch.Tensor) -> torch.Tensor:
        """Turn a read (B, state_dim) back by an age distribution (B, age_classes); class a = a + 1 steps."""
        n = self.state_dim // 2
        ages = torch.arange(1, age_probs.shape[1] + 1, device=read.device, dtype=read.dtype)
        back = torch.polar(torch.ones(len(ages), n, device=read.device, dtype=read.dtype), -ages[:, None] * self.omega)
        r = torch.complex(read[:, :n], read[:, n:]) * (age_probs.to(back.dtype) @ back)
        return torch.cat([r.real, r.imag], dim=-1)

    def forward(self, keys: torch.Tensor, values: torch.Tensor, query: torch.Tensor, gap: int = 0
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """keys (B, P, key_dim), values (B, P) int64, query (B, key_dim) -> value logits (B, num_values + 1)
        and age logits (B, age_classes) or None."""
        q = self.key_proj(query)
        read = self.read(self.key_proj(keys), self.value_embed(values), q, gap)
        h = self.trunk(torch.cat([q, self.read_norm(read)], dim=-1))
        if self.kind != "derotated":
            return self.head(h), None if self.age_head is None else self.age_head(h)
        age_logits = self.age_head(h)  # stage 1: when was it written; stage 2: read the value at that age
        read = self.derotate(read, F.softmax(age_logits, dim=-1))
        return self.head(self.trunk(torch.cat([q, self.read_norm(read)], dim=-1))), age_logits

    def write_path_parameters(self) -> int:
        shared = ("key_proj", "value_embed", "read_norm", "trunk", "head", "age_head")
        return sum(p.numel() for n, p in self.named_parameters() if n.split(".")[0] not in shared)


@dataclass(frozen=True)
class EpisodeTask:
    """Episodes of P key-value pairs and one query. Keys are fresh random unit vectors in every episode."""

    key_dim: int
    num_values: int
    train_pairs: tuple[int, int]  # P is uniform in this range, one P per batch
    absent_prob: float  # share of training queries whose key was never written (answer: "none")
    # CNRM-0b: a training batch has a noisy query of this std, and (independently) similar keys of
    # this cosine, each with probability train_shift_prob; 0 / None: clean training as in CNRM-0
    train_query_noise: float = 0.0
    train_similarity: float | None = None
    train_shift_prob: float = 0.5
    # CNRM-1: the read comes 0..train_gap_max steps after the last write (one gap per batch), and with
    # probability train_overwrite_prob the queried key was written twice (the later value is the answer)
    train_gap_max: int = 0
    train_overwrite_prob: float = 0.0

    @property
    def none_class(self) -> int:
        return self.num_values

    def _unit(self, shape, generator: torch.Generator) -> torch.Tensor:
        return F.normalize(torch.randn(*shape, self.key_dim, generator=generator), dim=-1)

    def sample_train_pairs(self, generator: torch.Generator) -> int:
        lo, hi = self.train_pairs
        return int(torch.randint(lo, hi + 1, (1,), generator=generator))

    def sample_train_options(self, generator: torch.Generator) -> dict:
        """Query noise and key similarity of one training batch (no random draw when both are off)."""
        out = {}
        if self.train_query_noise and float(torch.rand((), generator=generator)) < self.train_shift_prob:
            out["query_noise"] = self.train_query_noise
        if self.train_similarity is not None and float(torch.rand((), generator=generator)) < self.train_shift_prob:
            out["similarity"] = self.train_similarity
        if self.train_gap_max:
            out["gap"] = int(torch.randint(0, self.train_gap_max + 1, (1,), generator=generator))
        if self.train_overwrite_prob and float(torch.rand((), generator=generator)) < self.train_overwrite_prob:
            out["overwrite"] = True
        return out

    def batch(self, n: int, pairs: int, generator: torch.Generator, *, absent: float | None = None,
              query_noise: float = 0.0, similarity: float | None = None, position: int | None = None,
              gap: int = 0, overwrite: bool = False, overwrite_distance: int | None = None
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return keys (n, P, key_dim), values (n, P), query (n, key_dim), target (n,), age (n,).

        age: class gap + P - 1 - j, the steps between the write of the queried pair and the read, minus
        one; -100 (ignored by the loss) for an absent key.
        gap: steps between the last write and the read (only enters the age).
        overwrite: the queried key was also written earlier with another value; the later one is the answer
        (needs P >= 2; ignored for P = 1).
        overwrite_distance: writes between the two pairs of the queried key, plus one (1 = adjacent
        writes; default: the earlier pair is at a random earlier position). Needs distance < P.

        absent: share of queries with a key that was not written (default: absent_prob).
        query_noise: std of the noise added to the query key (norm of the noise relative to the unit key).
        similarity: cosine of every other stored key to the queried key (default: independent keys).
        position: index of the queried pair in writing order (0 = oldest; default: random).
        """
        rows = torch.arange(n)
        overwrite = overwrite and pairs >= 2
        if overwrite:
            j = torch.randint(overwrite_distance or 1, pairs, (n,), generator=generator)
        else:
            j = torch.randint(0, pairs, (n,), generator=generator) if position is None else torch.full((n,), position % pairs)
        keys = self._unit((n, pairs), generator)
        if similarity is not None:
            base = keys[rows, j]
            ortho = F.normalize(keys - (keys * base[:, None]).sum(-1, keepdim=True) * base[:, None], dim=-1)
            keys = similarity * base[:, None] + math.sqrt(1 - similarity**2) * ortho  # exact cosine to the base
            keys[rows, j] = base
        values = torch.randint(0, self.num_values, (n, pairs), generator=generator)
        if overwrite:  # an earlier pair gets the queried key and a different value
            first = (torch.rand(n, generator=generator) * j).long() if overwrite_distance is None else j - overwrite_distance
            keys[rows, first] = keys[rows, j]
            values[rows, first] = (values[rows, j] + torch.randint(1, self.num_values, (n,), generator=generator)) % self.num_values
        query, target = keys[rows, j].clone(), values[rows, j].clone()
        if query_noise:
            noise = torch.randn(n, self.key_dim, generator=generator) / math.sqrt(self.key_dim)
            query = F.normalize(query + query_noise * noise, dim=-1)
        gone = torch.rand(n, generator=generator) < (self.absent_prob if absent is None else absent)
        fresh = self._unit((n,), generator)
        age = torch.where(gone, -100, gap + pairs - 1 - j)
        return keys, values, torch.where(gone[:, None], fresh, query), torch.where(gone, self.none_class, target), age
