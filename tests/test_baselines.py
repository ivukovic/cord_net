import dataclasses

import pytest
import torch

from chordnet import ChordNet
from chordnet.baselines import BaselineModel, OscillatorSSMCore, matched_size


def _mode(cfg, mode):
    return dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, mode=mode))


@pytest.mark.parametrize("kind,mode", [("ossm", "full"), ("ossm", "disabled"), ("gru", "full"),
                                       ("gru", "disabled"), ("transformer", "disabled")])
def test_baseline_shapes_and_gradients(cfg, kind, mode):
    mcfg = _mode(cfg, mode)
    model = BaselineModel(mcfg, kind, 2 if kind == "transformer" else 16)
    tokens = torch.randint(0, mcfg.vocab_size, (3, 9))
    logits, state = model.forward_chunk(tokens, model.initial_state(3))
    assert logits.shape == (3, 9, mcfg.vocab_size)
    logits[:, -1].sum().backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if not n.startswith("memory") or mode != "disabled")


@pytest.mark.parametrize("kind", ["ossm", "gru"])
def test_chunked_forward_equals_full(cfg, kind):
    model = BaselineModel(cfg, kind, 16)
    tokens = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        full, _ = model.forward_chunk(tokens, model.initial_state(2))
        a, s = model.forward_chunk(tokens[:, :4], model.initial_state(2))
        b, _ = model.forward_chunk(tokens[:, 4:], s)
    torch.testing.assert_close(torch.cat([a, b], 1), full, rtol=1e-5, atol=1e-5)


def test_transformer_requires_disabled_memory(cfg):
    with pytest.raises(ValueError, match="disabled"):
        BaselineModel(_mode(cfg, "full"), "transformer", 2)


def test_ossm_is_exact_damped_oscillator(cfg):
    core = OscillatorSSMCore(cfg, 8)
    lam = core.eigenvalues()
    w, z, d = core.omega, core.zeta, cfg.oscillator.token_duration
    torch.testing.assert_close(lam.abs(), torch.exp(-z * w * d))  # decay of a damped mode
    assert bool((lam.abs() < 1).all())


def test_causality_transformer(cfg):
    model = BaselineModel(_mode(cfg, "disabled"), "transformer", 2)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    changed = tokens.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % cfg.vocab_size
    with torch.no_grad():
        a, _ = model.forward_chunk(tokens, model.initial_state(2))
        b, _ = model.forward_chunk(changed, model.initial_state(2))
    torch.testing.assert_close(a[:, :5], b[:, :5])


def test_matched_size_within_tolerance(cfg):
    target = sum(p.numel() for p in ChordNet(cfg).parameters())
    for kind in ("ossm", "gru"):
        _, n = matched_size(cfg, kind, target)
        assert abs(n - target) <= 0.10 * target
