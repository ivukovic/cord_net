import pytest
import torch

from chordnet.config import DelayedRecallConfig
from chordnet.data import DelayedRecallTask


def _task(k=4):
    return DelayedRecallTask(
        DelayedRecallConfig(
            num_symbols=16, num_distractors=16, num_interfering=k, train_delay=(10, 100), eval_delays=(20, 1000)
        )
    )


def test_layout_and_token_ids():
    task = _task(k=4)
    tokens, targets = task.batch(64, 30, torch.Generator().manual_seed(0))
    assert tokens.shape == (64, 33) and task.vocab_size == 34
    assert (tokens[:, 0] == task.mark_token).all()
    assert torch.equal(tokens[:, 1], targets)
    assert (tokens[:, -1] == task.query_token).all()
    filler = tokens[:, 2:-1]
    assert ((filler < 16).sum(1) == 4).all()  # exactly num_interfering unmarked keys
    assert (filler < task.query_token).all()  # no MARK or QUERY inside the filler


def test_no_interference_means_distractors_only():
    tokens, _ = _task(k=0).batch(32, 50, torch.Generator().manual_seed(1))
    filler = tokens[:, 2:-1]
    assert ((filler >= 16) & (filler < 32)).all()


def test_reproducible_for_same_seed():
    a = _task().batch(8, 20, torch.Generator().manual_seed(5))
    b = _task().batch(8, 20, torch.Generator().manual_seed(5))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_train_delay_sampling_in_range():
    task, gen = _task(), torch.Generator().manual_seed(2)
    delays = {task.sample_train_delay(gen) for _ in range(500)}
    assert min(delays) >= 10 and max(delays) <= 100 and len(delays) > 50


def test_config_validation():
    with pytest.raises(ValueError, match="num_interfering"):
        DelayedRecallConfig(16, 16, num_interfering=20, train_delay=(10, 100), eval_delays=(20,))
    with pytest.raises(ValueError, match="train_delay"):
        DelayedRecallConfig(16, 16, num_interfering=0, train_delay=(50, 10), eval_delays=(20,))
