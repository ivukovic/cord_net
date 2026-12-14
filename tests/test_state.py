import torch

from chordnet import detach_state, initial_state, reset_state


def _filled_state():
    s = initial_state(3, 4, 5)
    s.x = torch.randn(3, 4)
    s.v = torch.randn(3, 4)
    s.x_ema = torch.rand(3, 4) + 2
    s.v_ema = torch.rand(3, 4) + 2
    s.m = torch.randn(3, 5)
    s.gate_ema = torch.rand(3, 4, 4)
    s.gate_ready = torch.ones(3, dtype=torch.bool)
    return s


def test_initial_state_defaults():
    s = initial_state(2, 5, 7)
    for t in (s.x, s.v, s.x_ema, s.v_ema, s.m):
        assert t.dtype == torch.float32
    assert (s.x == 0).all() and (s.v == 0).all() and (s.m == 0).all()
    assert (s.x_ema == 1).all() and (s.v_ema == 1).all()
    assert s.gate_ema is None and not s.gate_ready.any()


def test_reset_is_row_selective():
    s = _filled_state()
    out = reset_state(s, torch.tensor([False, True, False]))
    for name in ("x", "v", "x_ema", "v_ema", "m", "gate_ema", "gate_ready"):
        before, after = getattr(s, name), getattr(out, name)
        assert torch.equal(after[[0, 2]], before[[0, 2]]), name
    assert (out.x[1] == 0).all() and (out.v[1] == 0).all() and (out.m[1] == 0).all()
    assert (out.x_ema[1] == 1).all() and (out.v_ema[1] == 1).all()
    assert not out.gate_ready[1]  # marked uninitialized, re-initialized by the next token
    assert torch.equal(out.gate_ema[1], s.gate_ema[1])  # values kept, ignored until re-init


def test_reset_clears_nonfinite_rows():
    s = _filled_state()
    s.x[1] = float("nan")
    s.m[1] = float("inf")
    out = reset_state(s, torch.tensor([False, True, False]))
    assert torch.isfinite(out.x).all() and torch.isfinite(out.m).all()


def test_detach_blocks_gradients():
    w = torch.tensor(2.0, requires_grad=True)
    s = _filled_state()
    s.x = s.x * w
    s.m = s.m * w
    d = detach_state(s)
    assert not d.x.requires_grad and not d.m.requires_grad
    assert d.gate_ema is not None and not d.gate_ema.requires_grad
