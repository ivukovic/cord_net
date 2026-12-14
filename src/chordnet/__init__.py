"""ChordNet v0.3 research prototype."""

from chordnet.pair_features import PairFeatures, pair_feature_dim
from chordnet.config import (
    PairFeaturesConfig,
    ChordNetConfig,
    CouplingConfig,
    MemoryConfig,
    ModelConfig,
    OscillatorConfig,
    ResonanceConfig,
    TrainConfig,
    config_from_dict,
    load_config,
)
from chordnet.coupling import DynamicCoupling, apply_laplacian, laplacian
from chordnet.decoder import Decoder
from chordnet.memory import SelectiveMemory
from chordnet.metrics import energy
from chordnet.model import ChordNet
from chordnet.oscillator import AmplitudeNormalizer, OscillatorBank, worst_case_coupled_omega_dt
from chordnet.resonance import HarmonicResonance, build_resonance
from chordnet.state import State, detach_state, initial_state, reset_state

__all__ = [
    "AmplitudeNormalizer",
    "PairFeatures",
    "PairFeaturesConfig",
    "ChordNet",
    "ChordNetConfig",
    "CouplingConfig",
    "Decoder",
    "DynamicCoupling",
    "MemoryConfig",
    "ModelConfig",
    "HarmonicResonance",
    "OscillatorBank",
    "OscillatorConfig",
    "ResonanceConfig",
    "SelectiveMemory",
    "State",
    "TrainConfig",
    "apply_laplacian",
    "build_resonance",
    "pair_feature_dim",
    "config_from_dict",
    "detach_state",
    "worst_case_coupled_omega_dt",
    "energy",
    "initial_state",
    "laplacian",
    "load_config",
    "reset_state",
]
