import pytest
import torch

from chordnet.config import AssociativeRecallConfig
from chordnet.data import AssociativeRecallTask

CFG = AssociativeRecallConfig(num_keys=16, num_values=16, num_distractors=8, train_pairs=(1, 8),
                              eval_pairs=(1, 2, 4, 8, 16), train_gap=(0, 10), eval_gaps=(10, 50), holdout_mod=5)


def _parse(task, tokens, pairs):
    c = task.cfg
    body = tokens[:, : 3 * pairs].reshape(tokens.shape[0], pairs, 3)
    return body[..., 0], body[..., 1] - c.num_keys, body[..., 2]


def test_layout_and_target():
    task = AssociativeRecallTask(CFG)
    g = torch.Generator().manual_seed(0)
    tokens, targets = task.batch(32, 4, 7, g)
    assert tokens.shape == (32, task.seq_len(4, 7))
    keys, values, sep = _parse(task, tokens, 4)
    assert bool((sep == task.sep_token).all())
    assert bool((tokens[:, -3] == task.query_token).all()) and bool((tokens[:, -1] == task.answer_token).all())
    qk = tokens[:, -2]
    for b in range(32):
        assert len(set(keys[b].tolist())) == 4  # distinct keys
        idx = (keys[b] == qk[b]).nonzero().item()
        assert targets[b].item() == values[b, idx].item() + CFG.num_keys
    filler = tokens[:, 12:12 + 7]
    lo = CFG.num_keys + CFG.num_values
    assert bool(((filler >= lo) & (filler < lo + CFG.num_distractors)).all())
    assert task.vocab_size == 16 + 16 + 8 + 3


def test_training_sequences_avoid_held_out_pairs():
    task = AssociativeRecallTask(CFG)
    g = torch.Generator().manual_seed(1)
    tokens, _ = task.batch(256, 16, 0, g)
    keys, values, _ = _parse(task, tokens, 16)
    assert not bool(task.held_out(keys, values).any())


def test_held_out_query_is_held_out_and_others_are_not():
    task = AssociativeRecallTask(CFG)
    g = torch.Generator().manual_seed(2)
    tokens, targets = task.batch(256, 4, 3, g, held_out_query=True)
    keys, values, _ = _parse(task, tokens, 4)
    qk = tokens[:, -2]
    vq = targets - CFG.num_keys
    assert bool(task.held_out(qk, vq).all())
    q_mask = keys == qk[:, None]
    assert not bool(task.held_out(keys, values)[~q_mask].any())
    assert bool((vq >= 0).all() and (vq < CFG.num_values).all())


def test_rejects_invalid():
    with pytest.raises(ValueError):
        AssociativeRecallConfig(16, 16, 8, (1, 8), (1, 17), (0, 10), (10,), 5)
    with pytest.raises(ValueError):
        AssociativeRecallConfig(16, 16, 8, (1, 8), (1,), (0, 10), (10,), 1)
