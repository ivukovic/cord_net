import pytest
import torch

from chordnet.config import TemporalXorConfig, config_from_dict
from chordnet.data import TemporalXorTask

CFG = TemporalXorConfig(num_distractors=8, train_gap=(0, 8), eval_gaps=(4, 8, 16, 32))


def test_layout_and_target():
    task = TemporalXorTask(CFG)
    g = torch.Generator().manual_seed(0)
    tokens, targets = task.batch(64, (3, 5, 2), g)
    assert tokens.shape == (64, task.seq_len((3, 5, 2))) == (64, 14)
    a, b = tokens[:, 3], tokens[:, 3 + 1 + 5]
    assert bool(((a < 2) & (b < 2)).all())
    assert bool((targets == (a ^ b)).all())
    assert bool((tokens[:, -2] == task.query_token).all()) and bool((tokens[:, -1] == task.answer_token).all())
    other = torch.ones(14, dtype=torch.bool)
    other[[3, 9]] = False
    other[-2:] = False
    assert bool(((tokens[:, other] >= 2) & (tokens[:, other] < 2 + CFG.num_distractors)).all())  # only distractors elsewhere
    assert task.vocab_size == 12


def test_bits_are_balanced_and_xor_is_not_predictable_from_one_bit():
    task = TemporalXorTask(CFG)
    g = torch.Generator().manual_seed(1)
    tokens, targets = task.batch(4096, (2, 2, 2), g)
    a, b = tokens[:, 2], tokens[:, 5]
    assert abs(targets.float().mean().item() - 0.5) < 0.05
    for bit in (a, b):  # target is independent of either bit alone
        assert abs(targets[bit == 1].float().mean().item() - 0.5) < 0.06


def test_zero_gaps_and_sample_train_range():
    task = TemporalXorTask(CFG)
    g = torch.Generator().manual_seed(2)
    tokens, _ = task.batch(8, (0, 0, 0), g)
    assert tokens.shape == (8, 4)
    seen = {task.sample_train(g) for _ in range(300)}
    assert all(0 <= x <= 8 for t in seen for x in t) and max(max(t) for t in seen) == 8


def test_config_dispatch_and_validation():
    import yaml
    from pathlib import Path
    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "xor.yaml").read_text(encoding="utf-8"))
    cfg = config_from_dict(raw)
    assert isinstance(cfg.task, TemporalXorConfig) and cfg.model.vocab_size == TemporalXorTask(cfg.task).vocab_size
    with pytest.raises(ValueError):
        TemporalXorConfig(0, (0, 8), (4,))
    with pytest.raises(ValueError):
        TemporalXorConfig(8, (3, 1), (4,))
    with pytest.raises(ValueError):
        TemporalXorConfig(8, (0, 8), ())


def test_unequal_gap_triples_config_and_layout():
    cfg = TemporalXorConfig(8, (0, 8), (4,), [[8, 16, 32], [32, 8, 64]])
    assert cfg.eval_gap_triples == ((8, 16, 32), (32, 8, 64))
    with pytest.raises(ValueError):
        TemporalXorConfig(8, (0, 8), (4,), [[1, 2]])
    task = TemporalXorTask(cfg)
    tokens, targets = task.batch(16, (2, 5, 1), torch.Generator().manual_seed(3))
    a, b = tokens[:, 2], tokens[:, 2 + 1 + 5]
    assert tokens.shape == (16, 12) and bool((targets == (a ^ b)).all())


def test_curriculum_schedule():
    import torch

    from chordnet.config import TemporalXorConfig
    from chordnet.data import TemporalXorTask

    cfg = TemporalXorConfig(num_distractors=8, train_gap=(0, 32), eval_gaps=(4,),
                            train_gap_schedule=[[500, 0, 8], [1000, 0, 16]])
    assert cfg.train_gap_at(1) == (0, 8) and cfg.train_gap_at(500) == (0, 8)
    assert cfg.train_gap_at(501) == (0, 16) and cfg.train_gap_at(1000) == (0, 16)
    assert cfg.train_gap_at(1001) == (0, 32)
    task = TemporalXorTask(cfg)
    gen = torch.Generator().manual_seed(0)
    assert max(max(task.sample_train(gen, 10)) for _ in range(200)) <= 8
    assert max(max(task.sample_train(gen, 2000)) for _ in range(200)) > 16
    # no schedule: step is ignored, so B2 sampling is unchanged
    plain = TemporalXorTask(TemporalXorConfig(num_distractors=8, train_gap=(0, 8), eval_gaps=(4,)))
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert plain.sample_train(g1) == plain.sample_train(g2, 700)
    import pytest
    with pytest.raises(ValueError):
        TemporalXorConfig(num_distractors=8, train_gap=(0, 32), eval_gaps=(4,), train_gap_schedule=[[500, 0, 8], [400, 0, 16]])
