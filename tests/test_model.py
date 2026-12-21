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


def test_uncoupled_model_skips_coupling_and_closed_form_matches(cfg):
    osc = dataclasses.replace(cfg.oscillator, kappa=0.0)
    torch.manual_seed(0)
    loop = ChordNet(dataclasses.replace(cfg, oscillator=osc))
    closed = ChordNet(dataclasses.replace(cfg, oscillator=dataclasses.replace(osc, integrator="closed_form")))
    closed.load_state_dict(loop.state_dict())
    tokens = _tokens(cfg)
    trace: dict = {}
    with torch.no_grad():
        a, state = loop.forward_chunk(tokens, loop.initial_state(3), trace)
        b, _ = closed.forward_chunk(tokens, closed.initial_state(3))
    assert "k" not in trace and state.gate_ema is None  # no K_t is computed at kappa = 0
    torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-4)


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


def test_hybrid_memory_path_transports():
    """Spec B5: osc_write / osc_read keep both transports; the write-path one reaches the
    output only through m, the read-path one feeds the read gate and the decoder."""
    from chordnet import load_config
    from chordnet.model import ChordNet as _ChordNet

    cfg = load_config("configs/assoc.yaml").model
    n = cfg.oscillator.num_strings
    for transport in ("osc_write", "osc_read", "gru_gru", "osc_osc"):
        torch.manual_seed(0)
        model = _ChordNet(cfg, transport=transport)
        second = {"osc_write": "cell", "osc_read": "cell", "gru_gru": "cell2", "osc_osc": "bank2"}[transport]
        for name in ("pair_features", "gru_pair_features", second):
            assert hasattr(model, name)
        assert hasattr(model, "bank") == (transport != "gru_gru")
        state = model.initial_state(3)
        assert state.gx.shape == (3, n) and state.gx_ema.shape == (3, n)
        tokens = torch.randint(0, cfg.vocab_size, (3, 6))
        logits, state = model.forward_chunk(tokens, state)
        assert logits.shape == (3, 6, cfg.vocab_size) and torch.isfinite(logits).all()
        assert state.gx is not None and torch.isfinite(state.gx).all()
        # the last token's logits: the write-path transport acts only through m written at
        # earlier tokens, so its pair features at the last token get no gradient from them
        write_pf = model.gru_pair_features if transport == "osc_read" else model.pair_features
        read_pf = model.pair_features if transport == "osc_read" else model.gru_pair_features
        logits[:, 0].sum().backward()  # first token: m is still 0, so only the read path counts
        assert all(p.grad is None or p.grad.abs().max() == 0 for p in write_pf.parameters())
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in read_pf.parameters())
        model.zero_grad()
        logits2, _ = model.forward_chunk(tokens, model.initial_state(3))
        logits2[:, -1].sum().backward()
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in write_pf.parameters())


def test_hybrid_state_reset_and_detach():
    from chordnet.state import detach_state, initial_state, reset_state

    s = initial_state(2, 4, 3, second_transport=True)
    s = type(s)(**{k: (None if t is None else (t + 5.0 if t.dtype.is_floating_point else t))
                   for k, t in s.tensors().items()})
    r = reset_state(s, torch.tensor([True, False]))
    assert r.gx[0].abs().sum() == 0 and (r.gx_ema[0] == 1).all() and (r.gx[1] == 5).all()
    assert detach_state(r).gv is not None
    assert initial_state(2, 4, 3).gx is None


def test_writer_pair_features_touch_only_the_write_path():
    """Spec B10: pair_features.writer_features changes the write-path projection only."""
    import dataclasses

    import pytest
    from chordnet import load_config
    from chordnet.model import ChordNet as _ChordNet
    from chordnet.pair_features import pair_feature_dim

    cfg = load_config("configs/assoc.yaml").model
    n = cfg.oscillator.num_strings
    amp = dataclasses.replace(cfg, pair_features=dataclasses.replace(cfg.pair_features, writer_features="amplitude"))
    w = _ChordNet(amp, transport="osc_write")
    assert w.pair_features.features == "amplitude" and w.gru_pair_features.features == "full"
    assert w.pair_features.proj.in_features == pair_feature_dim(n, "amplitude")
    q = _ChordNet(amp, transport="osc_read")
    assert q.gru_pair_features.features == "amplitude" and q.pair_features.features == "full"
    with pytest.raises(ValueError):
        _ChordNet(amp)
