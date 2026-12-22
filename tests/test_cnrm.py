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
    model = EpisodeModel(kind, TASK.key_dim, TASK.num_values, age_classes=64 if kind == "derotated" else None)
    keys, values, query, target, _ = TASK.batch(8, 5, _gen())
    logits, age_logits = model(keys, values, query)
    assert (age_logits is None) == (kind != "derotated")
    assert logits.shape == (8, TASK.num_values + 1) and bool(torch.isfinite(logits).all())
    torch.nn.functional.cross_entropy(logits, target).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_bounded_memories_have_the_same_state_size():
    keys, values, query, _, _ = TASK.batch(4, 7, _gen())
    for kind in ("resonant", "rotating", "derotated", "split", "decaying", "product", "vector", "gated"):
        torch.manual_seed(0)
        model = EpisodeModel(kind, TASK.key_dim, TASK.num_values, age_classes=64 if kind == "derotated" else None)
        read = model.read(model.key_proj(keys), model.value_embed(values), model.key_proj(query))
        assert read.shape == (4, STATE_DIM)
    gated, vector = (EpisodeModel(k, 16, 16).write_path_parameters() for k in ("gated", "vector"))
    assert abs(gated - vector) / gated < 0.01


def test_resonant_read_returns_the_stored_amplitude_and_superposes():
    torch.manual_seed(0)
    model = EpisodeModel("resonant", TASK.key_dim, TASK.num_values)
    keys, values, _, _, _ = TASK.batch(4, 3, _gen(), absent=0.0)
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
    keys, values, query, target, _ = TASK.batch(500, 8, _gen(), absent=0.0)
    torch.testing.assert_close(keys.norm(dim=-1), torch.ones(500, 8), atol=1e-5, rtol=0)
    hit = (keys * query[:, None]).sum(-1) > 1 - 1e-5  # the query is one of the stored keys
    assert bool((hit.sum(1) == 1).all()) and bool((values[hit] == target).all())
    _, _, _, t, age = TASK.batch(500, 8, _gen(), absent=1.0)
    assert bool((t == TASK.none_class).all()) and bool((age == -100).all())
    keys, _, query, _, _ = TASK.batch(500, 8, _gen(), absent=0.0, similarity=0.7)
    cos = (keys * query[:, None]).sum(-1)
    assert bool((((cos - 0.7).abs() < 1e-4) | (cos > 1 - 1e-5)).all())
    keys, _, query, _, _ = TASK.batch(2000, 8, _gen(), absent=0.0, query_noise=1.0)
    best = (keys * query[:, None]).sum(-1).max(1).values
    assert abs(best.mean().item() - 1 / math.sqrt(2)) < 0.05  # cosine to the true key about 1 / sqrt(1 + noise^2)
    keys, values, query, target, age = TASK.batch(50, 16, _gen(), absent=0.0, position=0, gap=3)
    torch.testing.assert_close(query, keys[:, 0])
    assert bool((target == values[:, 0]).all()) and bool((age == 3 + 15).all())  # oldest of 16, read 3 steps later
    keys, _, query, _, age = TASK.batch(50, 16, _gen(), absent=0.0, position=-1)
    torch.testing.assert_close(query, keys[:, -1])
    assert bool((age == 0).all())


def test_overwritten_key_answers_with_the_later_value():
    keys, values, query, target, age = TASK.batch(300, 8, _gen(), absent=0.0, overwrite=True)
    hit = (keys * query[:, None]).sum(-1) > 1 - 1e-5
    assert bool((hit.sum(1) == 2).all())  # the queried key was written twice
    later = 7 - hit.flip(1).int().argmax(1)
    rows = torch.arange(300)
    assert bool((values[rows, later] == target).all()) and bool((age == 7 - later).all())
    earlier = hit.int().argmax(1)
    assert bool((values[rows, earlier] != target).all())


def test_rotation_with_zero_frequency_is_the_static_trace_and_age_shifts_phase():
    torch.manual_seed(0)
    static = EpisodeModel("resonant", 16, 16, 64, age_classes=32)
    moving = EpisodeModel("rotating", 16, 16, 64, age_classes=32)
    moving.load_state_dict(static.state_dict(), strict=False)
    keys, values, query, _, _ = TASK.batch(4, 5, _gen(), absent=0.0)
    with torch.no_grad():
        k, v, q = static.key_proj(keys), static.value_embed(values), static.key_proj(query)
        moving.omega.zero_()
        torch.testing.assert_close(moving.read(k, v, q, gap=7), static.read(k, v, q), atol=1e-5, rtol=1e-5)
        moving.omega.fill_(0.1)  # one pair, read with its key: the stored amplitude turned by omega * age
        r = moving.read(k[:, :1], v[:, :1], k[:, 0], gap=4)
        u = torch.complex(static.amp_re(v[:, 0]), static.amp_im(v[:, 0])) * torch.polar(torch.tensor(1.0), torch.tensor(0.1 * 5))
        torch.testing.assert_close(r, torch.cat([u.real, u.imag], dim=-1), atol=1e-5, rtol=1e-5)
    logits, age_logits = moving(keys, values, query, gap=2)
    assert age_logits.shape == (4, 32)


def test_derotation_with_the_true_age_gives_the_static_read():
    torch.manual_seed(0)
    model = EpisodeModel("derotated", TASK.key_dim, TASK.num_values, age_classes=64)
    with pytest.raises(ValueError):
        EpisodeModel("derotated", TASK.key_dim, TASK.num_values)
    keys, values, _, _, age = TASK.batch(4, 3, _gen(), absent=0.0, position=1, gap=5)
    k, v = model.key_proj(keys), model.value_embed(values)
    stored = torch.cat([model.amp_re(v[:, 1]), model.amp_im(v[:, 1])], dim=-1)
    turned = model.read(k[:, 1:2], v[:, 1:2], k[:, 1], gap=6)  # the pair alone at the same age: 5 + 3 - 1 = 7 steps
    assert not torch.allclose(turned, stored, atol=1e-3)
    probs = torch.nn.functional.one_hot(age, 64).float()  # the age class of the queried pair
    torch.testing.assert_close(model.derotate(turned, probs), stored, atol=1e-4, rtol=1e-4)


def test_split_bank_turns_only_its_second_half():
    torch.manual_seed(0)
    model = EpisodeModel("split", TASK.key_dim, TASK.num_values)
    keys, values, _, _, _ = TASK.batch(4, 3, _gen(), absent=0.0)
    k, v = model.key_proj(keys), model.value_embed(values)
    a, b = (model.read(k, v, k[:, 0], gap=g).view(4, 2, 2, -1) for g in (0, 9))  # (re/im, static/turning, n/2)
    torch.testing.assert_close(a[:, :, 0], b[:, :, 0], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(a[:, :, 1], b[:, :, 1], atol=1e-3)


def test_decaying_trace_fades_with_age_and_does_not_turn():
    torch.manual_seed(0)
    model = EpisodeModel("decaying", TASK.key_dim, TASK.num_values)
    keys, values, _, _, _ = TASK.batch(4, 1, _gen(), absent=0.0)
    k, v = model.key_proj(keys), model.value_embed(values)
    stored = torch.cat([model.amp_re(v[:, 0]), model.amp_im(v[:, 0])], dim=-1)
    rate = torch.nn.functional.softplus(model.decay_raw)
    assert bool((rate > 0).all()) and math.isclose(rate.min().item(), 0.001, rel_tol=1e-3)
    read = model.read(k, v, k[:, 0], gap=4)  # one pair, 5 steps old
    torch.testing.assert_close(read, stored * torch.exp(-5 * rate).repeat(2), atol=1e-5, rtol=1e-4)


def test_overwrite_distance_places_the_earlier_write():
    keys, values, query, target, _ = TASK.batch(300, 8, _gen(), absent=0.0, overwrite=True, overwrite_distance=3)
    same = (keys * query[:, None]).sum(-1) > 1 - 1e-5
    assert bool((same.sum(1) == 2).all())
    pos = same.float().argmax(1), 7 - same.flip(1).float().argmax(1)  # earlier and later write of the queried key
    assert bool((pos[1] - pos[0] == 3).all())
    rows = torch.arange(300)
    assert bool((values[rows, pos[1]] == target).all()) and bool((values[rows, pos[0]] != target).all())
