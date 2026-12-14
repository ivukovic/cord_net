import dataclasses

import pytest
import torch

from chordnet import ChordNet, detach_state, reset_state
from chordnet.config import DelayedRecallConfig
from chordnet.data import DelayedRecallTask
from chordnet.training import autocast_context


def _model(cfg, mode="full"):
    torch.manual_seed(0)
    return ChordNet(dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, mode=mode)))


def _tokens(cfg, b=3, t=10, seed=1):
    return torch.randint(0, cfg.vocab_size, (b, t), generator=torch.Generator().manual_seed(seed))


def test_forward_shapes_finite_and_fp32_state(cfg):
    model = _model(cfg)
    logits, state = model.forward_chunk(_tokens(cfg), model.initial_state(3))
    assert logits.shape == (3, 10, cfg.vocab_size) and torch.isfinite(logits).all()
    for t in (state.x, state.v, state.x_ema, state.v_ema, state.m, state.gate_ema):
        assert t.dtype == torch.float32
    assert state.gate_ready.all()


def test_chunked_forward_matches_full_sequence(cfg):
    model = _model(cfg)
    tokens = _tokens(cfg, t=12)
    with torch.no_grad():
        full, _ = model.forward_chunk(tokens, model.initial_state(3))
        a, state = model.forward_chunk(tokens[:, :5], model.initial_state(3))
        b, _ = model.forward_chunk(tokens[:, 5:], state)
    assert torch.allclose(full, torch.cat([a, b], dim=1), atol=1e-5)


def test_gradients_reach_every_module(cfg):
    model = _model(cfg)
    logits, _ = model.forward_chunk(_tokens(cfg), model.initial_state(3))
    logits.logsumexp(-1).sum().backward()
    trainable = {n: m for n, m in model.named_children() if any(True for _ in m.parameters())}
    assert set(trainable) >= {"embed", "input_proj", "bank", "resonance", "coupling", "pair_features", "memory", "decoder"}
    for name, module in trainable.items():
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), name
        assert sum(g.abs().sum() for g in grads) > 0, name


def test_memory_read_affects_decoder_output(cfg):
    model = _model(cfg)
    tokens = _tokens(cfg, t=1)
    state = model.initial_state(3)
    with torch.no_grad():
        base, _ = model.forward_chunk(tokens, state)
        state.m = torch.randn_like(state.m)
        perturbed, _ = model.forward_chunk(tokens, state)
    assert not torch.allclose(base, perturbed)


@pytest.mark.parametrize("mode", ["disabled", "no_read"])
def test_memory_without_read_has_no_effect_on_output(cfg, mode):
    model = _model(cfg, mode)
    assert model.decoder.from_memory is None
    tokens = _tokens(cfg, t=4)
    state = model.initial_state(3)
    with torch.no_grad():
        base, _ = model.forward_chunk(tokens, state)
        state.m = torch.randn_like(state.m)
        perturbed, _ = model.forward_chunk(tokens, state)
    assert torch.allclose(base, perturbed)


def test_disabled_memory_is_not_updated(cfg):
    model = _model(cfg, "disabled")
    _, state = model.forward_chunk(_tokens(cfg), model.initial_state(3))
    assert (state.m == 0).all()


def test_reset_between_documents_matches_fresh_start(cfg):
    model = _model(cfg)
    doc_a, doc_b = _tokens(cfg, seed=1), _tokens(cfg, seed=2)
    with torch.no_grad():
        _, state = model.forward_chunk(doc_a, model.initial_state(3))
        state = reset_state(state, torch.tensor([False, True, False]))
        carried, _ = model.forward_chunk(doc_b, state)
        fresh, _ = model.forward_chunk(doc_b, model.initial_state(3))
    assert torch.allclose(carried[1], fresh[1], atol=1e-5)
    assert not torch.allclose(carried[0], fresh[0])


def test_detach_blocks_gradient_across_chunks(cfg):
    model = _model(cfg)
    tokens = _tokens(cfg, t=8)
    _, state = model.forward_chunk(tokens[:, :4], model.initial_state(3))
    state.x.retain_grad()
    logits, _ = model.forward_chunk(tokens[:, 4:], detach_state(state))
    logits.sum().backward()
    assert state.x.grad is None


def _train_step(cfg, device, precision):
    model = _model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    task = DelayedRecallTask(
        DelayedRecallConfig(num_symbols=16, num_distractors=16, num_interfering=1, train_delay=(4, 6), eval_delays=(8,))
    )
    assert task.vocab_size == cfg.vocab_size
    tokens, targets = task.batch(4, 4, torch.Generator().manual_seed(0))
    tokens, targets = tokens.to(device), targets.to(device)
    with autocast_context(precision, device):
        logits, state = model.forward_chunk(tokens, model.initial_state(4))
    loss = torch.nn.functional.cross_entropy(logits[:, -1].float(), targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    assert torch.isfinite(loss)
    assert state.x.dtype == state.m.dtype == torch.float32
    return loss


def test_one_training_step_cpu(cfg):
    _train_step(cfg, torch.device("cpu"), "fp32")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_one_training_step_cuda_bf16(cfg):
    _train_step(cfg, torch.device("cuda"), "bf16")


def test_trace_records_coupling_and_memory_gates(cfg):
    model = ChordNet(cfg)
    tokens = _tokens(cfg)
    trace: dict = {}
    with torch.no_grad():
        traced, _ = model.forward_chunk(tokens, model.initial_state(3), trace)
        plain, _ = model.forward_chunk(tokens, model.initial_state(3))
    torch.testing.assert_close(traced, plain)  # tracing must not change the computation
    n, t = cfg.oscillator.num_strings, tokens.shape[1]
    assert len(trace["k"]) == t and trace["k"][0].shape == (3, n, n)
    for key in ("write", "erase", "read", "saturation"):
        vals = torch.stack(trace[key])
        assert vals.shape == (t,) and bool(((vals >= 0) & (vals <= 1)).all())
    diag = model.bank.stability_diagnostics(torch.cat(trace["k"]))
    assert diag["stable"]


def test_loads_pre_b13_checkpoint_keys(cfg):
    """Checkpoints saved before the chord -> pair_features rename (B13) still load."""
    src = ChordNet(cfg)
    legacy = {k.replace("pair_features.", "chord.", 1): v for k, v in src.state_dict().items()}
    assert any(k.startswith("chord.") for k in legacy)
    dst = ChordNet(cfg)
    dst.load_state_dict(legacy)
    for k, v in src.state_dict().items():
        torch.testing.assert_close(dst.state_dict()[k], v)


def test_gru_transport_isolation_control():
    """Phase 3.z: transport="gru" drops the oscillator modules and keeps the rest."""
    import pytest
    from chordnet import load_config
    from chordnet.model import ChordNet as _ChordNet

    cfg = load_config("configs/assoc.yaml").model
    osc_model = _ChordNet(cfg)
    gru_model = _ChordNet(cfg, transport="gru")
    for name in ("bank", "coupling", "resonance", "input_proj"):
        assert not hasattr(gru_model, name)
    for name in ("embed", "normalizer", "pair_features", "memory", "decoder"):
        a = sum(p.numel() for p in getattr(osc_model, name).parameters())
        b = sum(p.numel() for p in getattr(gru_model, name).parameters())
        assert a == b
    total_osc = sum(p.numel() for p in osc_model.parameters())
    total_gru = sum(p.numel() for p in gru_model.parameters())
    assert abs(total_gru - total_osc) / total_osc <= 0.10
    tokens = torch.randint(0, cfg.vocab_size, (3, 7))
    logits, state = gru_model.forward_chunk(tokens, gru_model.initial_state(3))
    assert logits.shape == (3, 7, cfg.vocab_size)
    assert state.x.shape == (3, cfg.oscillator.num_strings)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert gru_model.cell.weight_hh.grad is not None
    with pytest.raises(ValueError):
        _ChordNet(cfg, transport="nope")
