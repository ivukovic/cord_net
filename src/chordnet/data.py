"""Synthetic tasks.

Marked delayed recall with interference (spec §14 Phase 2):
    [MARK, key, f_1, ..., f_D, QUERY] -> key at the QUERY position.
Token ids: keys 0..S-1, distractors S..S+R-1, QUERY = S+R, MARK = S+R+1.
num_interfering filler positions hold unmarked keys.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from chordnet.config import AssociativeRecallConfig, DelayedRecallConfig, TemporalXorConfig


@dataclass(frozen=True)
class DelayedRecallTask:
    cfg: DelayedRecallConfig

    @property
    def query_token(self) -> int:
        return self.cfg.num_symbols + self.cfg.num_distractors

    @property
    def mark_token(self) -> int:
        return self.query_token + 1

    @property
    def vocab_size(self) -> int:
        return self.mark_token + 1

    @staticmethod
    def seq_len(delay: int) -> int:
        return delay + 3

    def token_map(self) -> dict[str, list[int] | int]:
        s, r = self.cfg.num_symbols, self.cfg.num_distractors
        return {
            "keys": list(range(s)),
            "distractors": list(range(s, s + r)),
            "query": self.query_token,
            "mark": self.mark_token,
        }

    def sample_train_delay(self, generator: torch.Generator) -> int:
        lo, hi = self.cfg.train_delay
        return int(torch.randint(lo, hi + 1, (1,), generator=generator))

    def batch(
        self, batch_size: int, delay: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return tokens (B, delay+3) int64 and targets (B,) int64 (the marked key)."""
        s, r, k = self.cfg.num_symbols, self.cfg.num_distractors, self.cfg.num_interfering
        if k > delay:
            raise ValueError(f"num_interfering={k} exceeds delay={delay}")
        keys = torch.randint(0, s, (batch_size,), generator=generator)
        filler = torch.randint(s, s + r, (batch_size, delay), generator=generator)
        if k:
            pos = torch.rand(batch_size, delay, generator=generator).argsort(dim=1)[:, :k]
            filler.scatter_(1, pos, torch.randint(0, s, (batch_size, k), generator=generator))
        mark = torch.full((batch_size, 1), self.mark_token, dtype=torch.int64)
        query = torch.full((batch_size, 1), self.query_token, dtype=torch.int64)
        return torch.cat([mark, keys[:, None], filler, query], dim=1), keys


@dataclass(frozen=True)
class AssociativeRecallTask:
    """k_1 v_1 SEP ... k_P v_P SEP f_1..f_G QUERY k_q ANSWER -> v_q (spec §12.1)."""

    cfg: AssociativeRecallConfig

    @property
    def sep_token(self) -> int:
        c = self.cfg
        return c.num_keys + c.num_values + c.num_distractors

    @property
    def query_token(self) -> int:
        return self.sep_token + 1

    @property
    def answer_token(self) -> int:
        return self.sep_token + 2

    @property
    def vocab_size(self) -> int:
        return self.sep_token + 3

    @staticmethod
    def seq_len(pairs: int, gap: int) -> int:
        return 3 * pairs + gap + 3

    def token_map(self) -> dict:
        c = self.cfg
        k, v = c.num_keys, c.num_values
        return {"keys": list(range(k)), "values": list(range(k, k + v)),
                "distractors": list(range(k + v, k + v + c.num_distractors)),
                "sep": self.sep_token, "query": self.query_token, "answer": self.answer_token,
                "holdout_rule": f"(key + value_index) % {c.holdout_mod} == 0" if c.holdout_mod else "none"}

    def held_out(self, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """values are value indices 0..V-1."""
        if not self.cfg.holdout_mod:
            return torch.zeros_like(keys, dtype=torch.bool)
        return (keys + values) % self.cfg.holdout_mod == 0

    def sample_train(self, generator: torch.Generator) -> tuple[int, int]:
        plo, phi = self.cfg.train_pairs
        glo, ghi = self.cfg.train_gap
        return (int(torch.randint(plo, phi + 1, (1,), generator=generator)),
                int(torch.randint(glo, ghi + 1, (1,), generator=generator)))

    def _allowed_values(self, keys: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Uniform value indices avoiding held-out combinations (rejection resampling)."""
        values = torch.randint(0, self.cfg.num_values, keys.shape, generator=generator)
        bad = self.held_out(keys, values)
        while bool(bad.any()):
            values[bad] = torch.randint(0, self.cfg.num_values, (int(bad.sum()),), generator=generator)
            bad = self.held_out(keys, values)
        return values

    def batch(self, batch_size: int, pairs: int, gap: int, generator: torch.Generator,
              held_out_query: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return tokens (B, 3P+G+3) and targets (B,) (value token ids).

        held_out_query: the queried pair is forced to a held-out (key, value) combination;
        all other pairs avoid held-out combinations, as in training.
        """
        c = self.cfg
        if pairs > c.num_keys:
            raise ValueError(f"pairs={pairs} exceeds num_keys={c.num_keys}")
        keys = torch.rand(batch_size, c.num_keys, generator=generator).argsort(dim=1)[:, :pairs]
        values = self._allowed_values(keys, generator)
        q = torch.randint(0, pairs, (batch_size,), generator=generator)
        rows = torch.arange(batch_size)
        if held_out_query:
            if not c.holdout_mod:
                raise ValueError("held_out_query requires holdout_mod >= 2")
            kq = keys[rows, q]
            # held-out value indices for key k: v with (k + v) % h == 0
            offsets = torch.randint(0, -(-c.num_values // c.holdout_mod), (batch_size,), generator=generator)
            vq = (-kq) % c.holdout_mod + offsets * c.holdout_mod
            over = vq >= c.num_values
            while bool(over.any()):
                offsets = torch.randint(0, -(-c.num_values // c.holdout_mod), (int(over.sum()),), generator=generator)
                vq[over] = (-kq[over]) % c.holdout_mod + offsets * c.holdout_mod
                over = vq >= c.num_values
            values[rows, q] = vq
        sep = torch.full((batch_size, pairs), self.sep_token, dtype=torch.int64)
        body = torch.stack([keys, values + c.num_keys, sep], dim=2).reshape(batch_size, 3 * pairs)
        lo = c.num_keys + c.num_values
        filler = torch.randint(lo, lo + c.num_distractors, (batch_size, gap), generator=generator)
        tail = torch.stack([torch.full((batch_size,), self.query_token), keys[rows, q],
                            torch.full((batch_size,), self.answer_token)], dim=1)
        return torch.cat([body, filler, tail], dim=1), values[rows, q] + c.num_keys


@dataclass(frozen=True)
class TemporalXorTask:
    """f.. a f.. b f.. QUERY ANSWER -> a xor b (spec §12.4). Bits are tokens 0 and 1."""

    cfg: TemporalXorConfig

    @property
    def query_token(self) -> int:
        return 2 + self.cfg.num_distractors

    @property
    def answer_token(self) -> int:
        return self.query_token + 1

    @property
    def vocab_size(self) -> int:
        return self.query_token + 2

    @staticmethod
    def seq_len(gaps: tuple[int, int, int]) -> int:
        return sum(gaps) + 4

    def token_map(self) -> dict:
        return {"bits": [0, 1], "distractors": list(range(2, 2 + self.cfg.num_distractors)),
                "query": self.query_token, "answer": self.answer_token, "target": "a xor b as token id 0/1"}

    def sample_train(self, generator: torch.Generator, step: int | None = None) -> tuple[int, int, int]:
        """Three gap segments; with `step` the curriculum phase of that training step applies."""
        lo, hi = self.cfg.train_gap if step is None else self.cfg.train_gap_at(step)
        g = torch.randint(lo, hi + 1, (3,), generator=generator)
        return int(g[0]), int(g[1]), int(g[2])

    def batch(self, batch_size: int, gaps: tuple[int, int, int], generator: torch.Generator
              ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return tokens (B, g1+g2+g3+4) and targets (B,) in {0, 1}."""
        bits = torch.randint(0, 2, (batch_size, 2), generator=generator)

        def filler(n: int) -> torch.Tensor:
            return torch.randint(2, 2 + self.cfg.num_distractors, (batch_size, n), generator=generator)

        tail = torch.stack([torch.full((batch_size,), self.query_token), torch.full((batch_size,), self.answer_token)], dim=1)
        tokens = torch.cat([filler(gaps[0]), bits[:, :1], filler(gaps[1]), bits[:, 1:], filler(gaps[2]), tail], dim=1)
        return tokens, bits[:, 0] ^ bits[:, 1]
