import pytest
import torch

from readout.core import MODELS, TASKS, batch, evaluate, fit_readout, make, states, train


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_xor_has_two_bit_tokens_and_their_xor_as_label():
    x, y = batch("xor", 20, 200, gen(), "cpu")
    bits = (x >= 8) & (x <= 9)
    assert (bits.sum(dim=1) == 2).all()
    assert (x[:, -1] == 10).all()
    assert (((x == 9).sum(dim=1) % 2) == y).all()


def test_recall_label_is_the_first_token():
    x, y = batch("recall", 12, 200, gen(), "cpu")
    assert (x[:, 0] == y).all()
    assert (x[:, 1:-1] >= 16).all() and (x[:, -1] == 24).all()


def test_modsum_label_is_the_sum_of_digits_modulo_five():
    x, y = batch("modsum", 15, 200, gen(), "cpu")
    assert (x[:, :-1].sum(dim=1) % 5 == y).all()
    assert (x[:, -1] == 5).all()


@pytest.mark.parametrize("task", TASKS)
def test_tokens_and_labels_stay_in_range(task):
    vocab, classes = TASKS[task]
    x, y = batch(task, 9, 300, gen(), "cpu")
    assert 0 <= x.min() and x.max() < vocab
    assert 0 <= y.min() and y.max() < classes


@pytest.mark.parametrize("kind", MODELS)
def test_model_runs_at_any_length(kind):
    model = make(kind, "recall", 0, "cpu")
    for length in (8, 70):
        x, _ = batch("recall", length, 4, gen(), "cpu")
        assert model.features(x).shape == (4, 128)
        assert model(x).shape == (4, 16)


def test_same_seed_gives_the_same_model_and_states():
    a, b = make("gru", "xor", 3, "cpu"), make("gru", "xor", 3, "cpu")
    fa, _, ya = states(a, "xor", 16, 50, 7, chunk=50)
    fb, _, yb = states(b, "xor", 16, 50, 7, chunk=50)
    assert torch.equal(fa, fb) and torch.equal(ya, yb)


def test_readout_fits_a_linear_rule():
    x = torch.randn(600, 10, generator=gen())
    y = (x[:, 0] + 2 * x[:, 1] > 0).long()
    predict = fit_readout(x[:400], y[:400], 2)
    assert (predict(x[400:]) == y[400:]).float().mean() > 0.95


def test_training_lowers_the_loss_and_evaluate_reports_every_length():
    model = make("gru", "recall", 0, "cpu")
    loss = train(model, "recall", 0.003, 0, steps=300, size=32)
    assert loss < 2.5  # chance is ln 16 = 2.77
    out = evaluate(model, make("gru", "recall", 1, "cpu"), "recall", 0, lengths=(8, 16), fit=200, test=100)
    assert set(out) == {"model", "probe", "pooled", "control", "transfer"}
    assert set(out["model"]) == {"8", "16"}
    assert all(0.0 <= v <= 1.0 for v in out["pooled"].values())
