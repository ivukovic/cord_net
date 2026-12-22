"""ChordNet configuration.

Architecture-relevant fields have no defaults on purpose (spec §10: avoid implicit
defaults for parameters that materially change behavior). Every value must come
from a YAML file or explicit construction.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import yaml

EULER_CROMER_BOUND = 2.0  # undamped Euler-Cromer is stable for omega*dt < 2


@dataclass(frozen=True)
class OscillatorConfig:
    num_strings: int
    dt: float
    substeps: int
    # Target range for omega * token_duration at initialization (spec §4.7).
    omega_token_init: tuple[float, float]
    omega_min: float
    # alpha in omega_max = alpha * 2 / dt; frequencies are sigmoid-capped to [omega_min, omega_max].
    omega_max_factor: float
    # beta: the coupled system must satisfy sqrt(lambda_max(Omega^2 + kappa L)) * dt < 2 * beta.
    coupled_stability_factor: float
    zeta_init: tuple[float, float]
    zeta_min: float
    kappa: float
    # omega2: per-mode s = clamp(omega^2); constant: one fixed scalar = mean init clamp(omega^2)
    # (RMS-matched control without per-mode scaling, Phase 3.z); none: s = 1;
    # calibrated: fixed per-mode s_i giving every mode the same simulated RMS response at init,
    # equal to the mean response under omega2 (Phase 3.z equal-response control);
    # calibrated_learned: per-mode s_i = clamp(exp(log_s_i)), log_s a parameter initialised at
    # the calibrated scales (init-only calibration control).
    # calibrated_global: calibrated per-mode scales times one learned global gain exp(log_gain),
    # log_gain initialised at 0 (global-gain control).
    excitation_scaling: Literal[
        "none", "omega2", "constant", "calibrated", "calibrated_learned", "calibrated_global"
    ]
    excitation_scale_bounds: tuple[float, float]
    stability_strict: bool
    amp_ema_momentum: float
    amp_eps: float
    # Phase 3.z ablation: false keeps omega at its log-spaced init (no gradient).
    learn_omega: bool = True
    # false: the learned excitation-scale parameters (log_scale, log_gain) get weight_decay 0.
    scale_decay: bool = True
    # fixed multiplier on the calibrated scales: s_i = clamp(gain * s_i^cal); only for "calibrated"
    # (fixed-gain control for the learned global gain).
    excitation_gain: float = 1.0
    # substeps: Euler-Cromer loop, S substeps per token. closed_form: the same S substeps as one
    # affine map per token (OscillatorBank.token_map); needs kappa = 0, equal up to rounding.
    integrator: Literal["substeps", "closed_form"] = "substeps"

    @property
    def token_duration(self) -> float:
        return self.substeps * self.dt

    @property
    def omega_max(self) -> float:
        return self.omega_max_factor * EULER_CROMER_BOUND / self.dt

    def __post_init__(self) -> None:
        if self.num_strings < 2:
            raise ValueError("num_strings must be >= 2")
        if self.dt <= 0 or self.substeps < 1:
            raise ValueError("dt must be > 0 and substeps >= 1")
        if self.integrator == "closed_form" and self.kappa != 0:
            raise ValueError("integrator=closed_form needs kappa = 0 (the coupled bank is not a per-mode map)")
        if not 0 < self.omega_max_factor < 1:
            raise ValueError("omega_max_factor (alpha) must lie in (0, 1)")
        if not self.omega_max_factor <= self.coupled_stability_factor < 1:
            raise ValueError("coupled_stability_factor (beta) must satisfy alpha <= beta < 1")
        if not 0 < self.omega_min < self.omega_max:
            raise ValueError("need 0 < omega_min < omega_max")
        lo, hi = self.omega_token_init
        if not 0 < lo <= hi:
            raise ValueError("omega_token_init must satisfy 0 < lo <= hi")
        if not (self.omega_min < lo / self.token_duration and hi / self.token_duration < self.omega_max):
            raise ValueError(
                f"omega_token_init maps to [{lo / self.token_duration:.3g}, {hi / self.token_duration:.3g}], "
                f"outside the open interval (omega_min, omega_max) = ({self.omega_min}, {self.omega_max:.3g})"
            )
        zlo, zhi = self.zeta_init
        if not self.zeta_min < zlo <= zhi:
            raise ValueError("zeta_init must satisfy zeta_min < lo <= hi")
        if self.kappa < 0:
            raise ValueError("kappa must be nonnegative")
        smin, smax = self.excitation_scale_bounds
        if not 0 < smin <= smax:
            raise ValueError("excitation_scale_bounds must satisfy 0 < min <= max")
        if not 0 <= self.amp_ema_momentum < 1:
            raise ValueError("amp_ema_momentum must lie in [0, 1)")


RESONANCE_KINDS = ("harmonic_baseline", "continuous_kernel", "learned")


@dataclass(frozen=True)
class ResonanceConfig:
    kind: Literal["harmonic_baseline", "continuous_kernel", "learned"]
    harmonic_ratios: tuple[float, ...]
    temperature: float  # tau_r of the soft-min
    sigma: float  # initial value of the learnable bandwidth sigma_r
    sigma_min: float  # floor: sigma_r = sigma_min + softplus(s)

    def __post_init__(self) -> None:
        if self.kind not in RESONANCE_KINDS:
            raise ValueError(f"resonance.kind must be one of {RESONANCE_KINDS}, got {self.kind!r}")
        if not self.harmonic_ratios or any(q <= 0 for q in self.harmonic_ratios):
            raise ValueError("harmonic_ratios must be positive and non-empty")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < self.sigma_min < self.sigma:
            raise ValueError("need 0 < sigma_min < sigma")


@dataclass(frozen=True)
class CouplingConfig:
    context_dim: int  # embed_dim + num_strings when used in ChordNet: g_t = [e_t ; x_hat_{t-1}]
    rank: int
    bias: float
    ema_rho: float
    max_gate_delta: float | None  # null = plain EMA step

    def __post_init__(self) -> None:
        if self.rank < 1 or self.context_dim < 1:
            raise ValueError("rank and context_dim must be >= 1")
        if not 0 <= self.ema_rho < 1:
            raise ValueError("ema_rho must lie in [0, 1)")
        if self.max_gate_delta is not None and self.max_gate_delta <= 0:
            raise ValueError("max_gate_delta must be positive or null")


@dataclass(frozen=True)
class PairFeaturesConfig:
    dim: int
    features: Literal["full", "full_half", "amplitude", "phase", "none"]
    # two-transport models only (spec B10): features of the write-path transport; None = features
    writer_features: Literal["full", "full_half", "amplitude", "phase", "none"] | None = None

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError("pair_features dim must be >= 1")


@dataclass(frozen=True)
class MemoryConfig:
    dim: int
    bound: float  # M
    write_scale: float  # eta
    mode: Literal["full", "disabled", "no_read", "no_write", "no_erase"]
    # fixed gain on c_t where the write, erase and candidate gates read it; not on the read gate
    # (spec B18)
    write_input_gain: float = 1.0
    # selective: the gated vector memory of spec §6. resonant / product: superposition memories with
    # built-in binding (TraceMemory, spec CNRM-2); dim is the number of real state values, so a
    # resonant memory has dim / 2 resonators. They support mode = full only.
    kind: Literal["selective", "resonant", "product"] = "selective"

    def __post_init__(self) -> None:
        if self.dim < 1 or self.bound <= 0 or self.write_scale <= 0:
            raise ValueError("memory dim, bound and write_scale must be positive")
        if self.kind != "selective" and (self.mode != "full" or self.dim % 2):
            raise ValueError("resonant and product memories need mode = full and an even dim")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    embed_dim: int
    decoder_dim: int
    oscillator: OscillatorConfig
    resonance: ResonanceConfig
    coupling: CouplingConfig
    pair_features: PairFeaturesConfig
    memory: MemoryConfig
    # None: token input through an embedding table. A number: real-valued input of that many
    # channels per step through a linear layer (spec B25); vocab_size is then the number of classes.
    input_dim: int | None = None

    def __post_init__(self) -> None:
        expected = self.embed_dim + self.oscillator.num_strings
        if self.coupling.context_dim != expected:
            raise ValueError(
                f"coupling.context_dim must equal embed_dim + num_strings = {expected} "
                "(gate input is [e_t ; x_hat_{t-1}])"
            )


@dataclass(frozen=True)
class TrainConfig:
    device: Literal["auto", "cpu", "cuda"]
    precision: Literal["fp32", "bf16"]
    batch_size: int
    chunk_len: int
    steps: int
    lr: float
    weight_decay: float
    grad_clip: float
    eval_every: int
    eval_batches: int


@dataclass(frozen=True)
class DelayedRecallConfig:
    """Marked delayed recall with interference (spec §14 Phase 2)."""

    num_symbols: int
    num_distractors: int
    num_interfering: int
    train_delay: tuple[int, int]
    eval_delays: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.num_symbols < 2 or self.num_distractors < 1:
            raise ValueError("need num_symbols >= 2 and num_distractors >= 1")
        lo, hi = self.train_delay
        if not 1 <= lo <= hi:
            raise ValueError("train_delay must satisfy 1 <= min <= max")
        if self.num_interfering < 0 or self.num_interfering > lo:
            raise ValueError("num_interfering must lie in [0, train_delay min]")
        if not self.eval_delays or min(self.eval_delays) < self.num_interfering:
            raise ValueError("eval_delays must be non-empty and >= num_interfering")


@dataclass(frozen=True)
class AssociativeRecallConfig:
    """Multi-pair key-value associative recall (spec §12.1)."""

    num_keys: int
    num_values: int
    num_distractors: int
    train_pairs: tuple[int, int]
    eval_pairs: tuple[int, ...]
    train_gap: tuple[int, int]
    eval_gaps: tuple[int, ...]
    holdout_mod: int  # (key + value) % holdout_mod == 0 is held out of training; 0 = none

    def __post_init__(self) -> None:
        if self.num_keys < 2 or self.num_values < 2 or self.num_distractors < 1:
            raise ValueError("need num_keys >= 2, num_values >= 2, num_distractors >= 1")
        lo, hi = self.train_pairs
        if not 1 <= lo <= hi or max(self.eval_pairs) > self.num_keys:
            raise ValueError("pairs must satisfy 1 <= min <= max and never exceed num_keys")
        glo, ghi = self.train_gap
        if not 0 <= glo <= ghi or min(self.eval_gaps) < 0:
            raise ValueError("gaps must be >= 0 with min <= max")
        if self.holdout_mod < 0 or self.holdout_mod == 1:
            raise ValueError("holdout_mod must be 0 (none) or >= 2")


@dataclass(frozen=True)
class TemporalXorConfig:
    """Temporal XOR of two bits separated by distractors (spec §12.4)."""

    num_distractors: int
    train_gap: tuple[int, int]  # each of the three gap segments is drawn uniformly from this range
    eval_gaps: tuple[int, ...]  # all three segments equal to g
    eval_gap_triples: tuple[tuple[int, int, int], ...] = ()  # unequal (g1, g2, g3) evaluation cells
    # curriculum: (last_step, lo, hi) phases in step order; steps after the last phase use train_gap
    train_gap_schedule: tuple[tuple[int, int, int], ...] = ()

    def train_gap_at(self, step: int) -> tuple[int, int]:
        """Gap range for 1-based training step `step`."""
        for last, lo, hi in self.train_gap_schedule:
            if step <= last:
                return lo, hi
        return tuple(self.train_gap)

    def __post_init__(self) -> None:
        object.__setattr__(self, "eval_gap_triples", tuple(tuple(t) for t in self.eval_gap_triples))
        object.__setattr__(self, "train_gap_schedule", tuple(tuple(t) for t in self.train_gap_schedule))
        ends = [t[0] for t in self.train_gap_schedule]
        if any(len(t) != 3 or not 0 <= t[1] <= t[2] for t in self.train_gap_schedule) or ends != sorted(set(ends)):
            raise ValueError("train_gap_schedule entries must be (last_step, lo, hi) with increasing last_step")
        if any(len(t) != 3 or min(t) < 0 for t in self.eval_gap_triples):
            raise ValueError("eval_gap_triples entries must be three gaps >= 0")
        if self.num_distractors < 1:
            raise ValueError("need num_distractors >= 1")
        glo, ghi = self.train_gap
        if not 0 <= glo <= ghi or not self.eval_gaps or min(self.eval_gaps) < 0:
            raise ValueError("gaps must be >= 0 with min <= max and eval_gaps non-empty")


@dataclass(frozen=True)
class PhasePairConfig:
    """Which pair of four noisy sinusoid channels is harmonically phase-locked (spec B25)."""

    seq_len: int
    omega_bands: tuple[tuple[float, float], ...]  # fundamental frequencies in training, rad per step: a band, then uniform in it
    omega_gap: float  # minimum |omega_1 - omega_2| between the fundamentals of the two pairs
    phase_offset_min: float  # harmonic phase of the pair that is not locked: in [min, 2 pi - min]
    noise: float  # std of the additive Gaussian noise (signal amplitude 1)
    eval_noise: float  # noise of the "more noise" evaluation cell
    eval_seq_len: int  # length of the "longer sequence" evaluation cell
    eval_omega_band: tuple[float, float]  # fundamental band of the "unseen frequencies" evaluation cell

    def __post_init__(self) -> None:
        object.__setattr__(self, "omega_bands", tuple(tuple(b) for b in self.omega_bands))
        bands = (*self.omega_bands, self.eval_omega_band)
        if any(len(b) != 2 or not 0 < b[0] < b[1] < math.pi / 2 for b in bands):
            raise ValueError("fundamental bands must satisfy 0 < lo < hi < pi / 2: the harmonic stays below Nyquist")
        # two frequencies omega_gap apart must exist: in the evaluation band, and in a single training band
        single = [self.eval_omega_band] + (list(self.omega_bands) if len(self.omega_bands) == 1 else [])
        if any(b[1] - b[0] <= self.omega_gap for b in single):
            raise ValueError("omega_gap must be smaller than the width of a band that is used alone")
        if not 0 < self.phase_offset_min < math.pi or self.seq_len < 2 or min(self.noise, self.eval_noise) < 0:
            raise ValueError("need 0 < phase_offset_min < pi, seq_len >= 2 and noise >= 0")


@dataclass(frozen=True)
class ChordNetConfig:
    seed: int
    model: ModelConfig
    train: TrainConfig | None
    task: DelayedRecallConfig | AssociativeRecallConfig | TemporalXorConfig | PhasePairConfig | None

    def to_dict(self) -> dict:
        return asdict(self)


def _tuplify(section: dict) -> dict:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in section.items()}


def config_from_dict(raw: dict) -> ChordNetConfig:
    m = raw["model"]
    model = ModelConfig(
        vocab_size=m["vocab_size"],
        embed_dim=m["embed_dim"],
        decoder_dim=m["decoder_dim"],
        oscillator=OscillatorConfig(**_tuplify(m["oscillator"])),
        resonance=ResonanceConfig(**_tuplify(m["resonance"])),
        coupling=CouplingConfig(**m["coupling"]),
        pair_features=PairFeaturesConfig(**m["pair_features"] if "pair_features" in m else m["chord"]),  # "chord": pre-B13 configs
        memory=MemoryConfig(**m["memory"]),
        input_dim=m.get("input_dim"),
    )
    train = TrainConfig(**raw["train"]) if raw.get("train") else None
    task = None
    if raw.get("task"):
        t = _tuplify(raw["task"])
        kind = (AssociativeRecallConfig if "num_keys" in t else DelayedRecallConfig if "num_symbols" in t
                else PhasePairConfig if "omega_bands" in t else TemporalXorConfig)
        task = kind(**t)
    return ChordNetConfig(seed=raw["seed"], model=model, train=train, task=task)


def load_config(path: str | Path) -> ChordNetConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
