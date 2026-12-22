import pytest
import torch

from chordnet import MemoryConfig, SelectiveMemory
from chordnet.memory import TraceMemory


def _mem(mode="full", dim=6, rep_dim=4):
    torch.manual_seed(0)
    return SelectiveMemory(rep_dim, MemoryConfig(dim=dim, bound=2.0, write_scale=0.5, mode=mode))


def test_update_stays_bounded_under_extreme_input():
    mem = _mem()
    with torch.no_grad():
        mem.write_gate.bias.fill_(20.0)
        mem.erase_gate.bias.fill_(-20.0)
    m = torch.zeros(3, 6)
    for _ in range(500):
        _, m = mem(100 * torch.randn(3, 4), m)
    assert torch.isfinite(m).all() and (m.abs() < 2.0).all()


def test_update_is_differentiable():
    mem = _mem()
    c = torch.randn(3, 4, requires_grad=True)
    read, m = mem(c, torch.randn(3, 6))
    (read.sum() + m.sum()).backward()
    for lin in (mem.write_gate, mem.erase_gate, mem.candidate, mem.read_gate):
        assert torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum() > 0
    assert c.grad.abs().sum() > 0


def test_read_uses_memory_before_write():
    mem = _mem()
    c, m = torch.randn(3, 4), torch.randn(3, 6)
    read, _ = mem(c, m)
    expected = torch.sigmoid(mem.read_gate(torch.cat([c, m], -1))) * m
    assert torch.allclose(read, expected)


def test_disabled_removes_read_and_update():
    mem = _mem("disabled")
    m = torch.randn(3, 6)
    read, m_next = mem(torch.randn(3, 4), m)
    assert read is None and m_next is m


def test_no_read_still_updates():
    mem = _mem("no_read")
    m = torch.randn(3, 6)
    read, m_next = mem(torch.randn(3, 4), m)
    assert read is None and not torch.allclose(m_next, m)


def test_no_write_keeps_empty_memory_empty():
    mem = _mem("no_write")
    m = torch.zeros(3, 6)
    for _ in range(5):
        _, m = mem(torch.randn(3, 4), m)
    assert (m == 0).all()


def test_no_erase_bypasses_erase_gate():
    mem = _mem("no_erase")
    _, m = mem(torch.randn(3, 4), torch.randn(3, 6))
    m.sum().backward()
    assert mem.erase_gate.weight.grad is None
    assert mem.write_gate.weight.grad is not None


def test_erase_bias_initialization_retains_memory():
    mem = _mem()
    assert torch.allclose(torch.sigmoid(mem.erase_gate.bias), torch.tensor(0.0474), atol=1e-3)


@pytest.mark.parametrize("kind", ["resonant", "product"])
def test_trace_memory_reads_before_writing_and_superposes(kind):
    torch.manual_seed(0)
    cfg = MemoryConfig(dim=16, bound=2.0, write_scale=0.5, mode="full", kind=kind)
    mem = TraceMemory(8, cfg)
    c1, c2, q = torch.randn(3, 8), torch.randn(3, 8), torch.randn(3, 8)
    m0 = torch.zeros(3, 16)
    read0, m1 = mem(c1, m0, c_read=q)
    assert read0.shape == (3, 16) and bool((read0 == 0).all())  # the read sees the state before the write
    _, m12 = mem(c2, m1, c_read=q)
    _, m2 = mem(c2, m0, c_read=q)
    torch.testing.assert_close(m12, m1 + m2, atol=1e-6, rtol=1e-5)  # writes add up
    read1, _ = mem(c1, m1, c_read=q)
    assert bool(torch.isfinite(read1).all()) and read1.abs().sum() > 0


def test_trace_memory_needs_full_mode():
    with pytest.raises(ValueError):
        MemoryConfig(dim=16, bound=2.0, write_scale=0.5, mode="disabled", kind="resonant")
