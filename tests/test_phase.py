from pathlib import Path

import torch

from chordnet import ChordNet, load_config
from chordnet.baselines import BaselineModel
from chordnet.data import PhasePairTask

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "phase.yaml"


def _clean(task, n=512, **kw):
    return task.batch(n, torch.Generator().manual_seed(0), noise=0.0, **kw)


def test_label_is_the_phase_locked_harmonic_pair():
    task = PhasePairTask(load_config(CONFIG).task)
    x, y = _clean(task)
    assert x.shape == (512, task.cfg.seq_len, 4) and x.dtype == torch.float32
    assert set(y.tolist()) == set(range(6))

    def lock_error(u, v):  # locked: harmonic = cos(2 theta) = 1 - 2 sin(theta)^2, in one of the two role orders
        return torch.minimum((v - (1 - 2 * u * u)).abs().amax(1), (u - (1 - 2 * v * v)).abs().amax(1))

    for i, (a, b) in enumerate(task.PAIRS):
        rows = x[y == i]
        c, d = (ch for ch in range(4) if ch not in (a, b))
        assert bool((lock_error(rows[:, :, a], rows[:, :, b]) < 1e-4).all())
        assert bool((lock_error(rows[:, :, c], rows[:, :, d]) > 0.3).all())  # same 1:2 ratio, harmonic phase off


def test_pairwise_correlation_does_not_reveal_the_class():
    task = PhasePairTask(load_config(CONFIG).task)
    x, y = _clean(task, n=6000)
    pairs = torch.tensor(task.PAIRS)
    corr = (x[:, :, pairs[:, 0]] * x[:, :, pairs[:, 1]]).mean(1)  # (B, 6)
    locked = corr[torch.arange(len(y)), y]
    other = corr[torch.arange(len(y)), 5 - y]  # the complementary pair: PAIRS[5 - i] is the complement of PAIRS[i]
    assert abs(locked.mean().item()) < 0.01 and abs(other.mean().item()) < 0.01
    assert abs(locked.abs().mean().item() - other.abs().mean().item()) < 0.01


def test_single_channel_carries_no_class_information():
    task = PhasePairTask(load_config(CONFIG).task)
    x, y = _clean(task, n=6000)
    power = x.pow(2).mean(1)  # (B, 4): per-channel power is the same in every class
    for i in range(6):
        torch.testing.assert_close(power[y == i].mean(0), power.mean(0), atol=0.03, rtol=0)


def test_evaluation_cells_shift_one_factor():
    cfg = load_config(CONFIG).task
    task = PhasePairTask(cfg)
    assert _clean(task, seq_len=cfg.eval_seq_len)[0].shape[1] == cfg.eval_seq_len
    x, _ = task.batch(2000, torch.Generator().manual_seed(1), noise=cfg.eval_noise)
    assert abs(x.var().item() - (0.5 + cfg.eval_noise**2)) < 0.05  # sinusoid power 0.5 plus noise


def test_models_take_real_valued_input():
    cfg = load_config(CONFIG)
    x, _ = PhasePairTask(cfg.task).batch(3, torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    for model in (ChordNet(cfg.model), BaselineModel(cfg.model, "gru", 16)):
        logits, _ = model.forward_chunk(x, model.initial_state(3))
        assert logits.shape == (3, cfg.task.seq_len, 6) and bool(torch.isfinite(logits).all())
