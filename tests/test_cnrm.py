import math

import pytest
import torch

from chordnet.cnrm import KINDS, STATE_DIM, EpisodeModel, EpisodeTask

TASK = EpisodeTask(key_dim=16, num_values=16, train_pairs=(1, 16), absent_prob=0.15)


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("kind", KINDS)
def test_models_run_and_train(kind):
    torch.manual_seed(0)
    model = EpisodeModel(kind, TASK.key_dim, TASK.num_values)
    keys, values, query, target = TASK.batch(8, 5, _gen())
    logits = model(keys, values, query)
    assert logits.shape == (8, TASK.num_values + 1) and bool(torch.isfinite(logits).all())
    torch.nn.functional.cross_entropy(logits, target).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_bounded_memories_have_the_same_state_size():
    keys, values, query, _ = TASK.batch(4, 7, _gen())
    for kind in ("resonant", "product", "vector", "gated"):
        torch.manual_seed(0)
        model = EpisodeModel(kind, TASK.key_dim, TASK.num_values)
        read = model.read(model.key_proj(keys), model.value_embed(values), model.key_proj(query))
        assert read.shape == (4, STATE_DIM)
    gated, vector = (EpisodeModel(k, 16, 16).write_path_parameters() for k in ("gated", "vector"))
    assert abs(gated - vector) / gated < 0.01


def test_resonant_read_returns_the_stored_amplitude_and_superposes():
    torch.manual_seed(0)
    model = EpisodeModel("resonant", TASK.key_dim, TASK.num_values)
    keys, values, _, _ = TASK.batch(4, 3, _gen(), absent=0.0)
    k, v = model.key_proj(keys), model.value_embed(values)
    stored = torch.cat([model.amp_re(v), model.amp_im(v)], dim=-1)  # (4, 3, 64): what each pair wrote
    alone = model.read(k[:, :1], v[:, :1], k[:, 0])  # one pair, read with its own key
    torch.testing.assert_close(alone, stored[:, 0], atol=1e-5, rtol=1e-5)
    both = model.read(k, v, k[:, 0])  # the trace is a sum: the other pairs add to the read
    rest = model.read(k[:, 1:], v[:, 1:], k[:, 0])
    torch.testing.assert_close(both, alone + rest, atol=1e-5, rtol=1e-5)
    # the order of writing does not matter for a superposition
    torch.testing.assert_close(model.read(k.flip(1), v.flip(1), k[:, 0]), both, atol=1e-5, rtol=1e-5)


def test_episode_options():
    keys, values, query, target = TASK.batch(500, 8, _gen(), absent=0.0)
    torch.testing.assert_close(keys.norm(dim=-1), torch.ones(500, 8), atol=1e-5, rtol=0)
    hit = (keys * query[:, None]).sum(-1) > 1 - 1e-5  # the query is one of the stored keys
    assert bool((hit.sum(1) == 1).all()) and bool((values[hit] == target).all())
    _, _, _, t = TASK.batch(500, 8, _gen(), absent=1.0)
    assert bool((t == TASK.none_class).all())
    keys, _, query, _ = TASK.batch(500, 8, _gen(), absent=0.0, similarity=0.7)
    cos = (keys * query[:, None]).sum(-1)
    assert bool((((cos - 0.7).abs() < 1e-4) | (cos > 1 - 1e-5)).all())
    keys, _, query, _ = TASK.batch(2000, 8, _gen(), absent=0.0, query_noise=1.0)
    best = (keys * query[:, None]).sum(-1).max(1).values
    assert abs(best.mean().item() - 1 / math.sqrt(2)) < 0.05  # cosine to the true key about 1 / sqrt(1 + noise^2)
    keys, values, query, target = TASK.batch(50, 16, _gen(), absent=0.0, position=0)
    torch.testing.assert_close(query, keys[:, 0])
    assert bool((target == values[:, 0]).all())
    keys, _, query, _ = TASK.batch(50, 16, _gen(), absent=0.0, position=-1)
    torch.testing.assert_close(query, keys[:, -1])
