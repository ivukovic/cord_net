import pytest
import torch

from wavy.records import RECORDS, accuracy


@pytest.mark.parametrize("name", RECORDS)
def test_one_pair_without_noise_is_read_exactly(name):
    assert accuracy(name, 1, 0.0, records=200, chunk=100) == 1.0


@pytest.mark.parametrize("name", RECORDS)
def test_record_shape_and_scores_shape(name):
    gen = torch.Generator().manual_seed(0)
    values = torch.randint(0, 16, (5, 4), generator=gen)
    record, read = RECORDS[name](values, 512, 16, gen)
    assert record.shape == (5, 512)
    assert record.dtype == torch.float32
    assert read(record).shape == (5, 4, 16)


@pytest.mark.parametrize("name", ["frequency", "slots", "slots64"])
def test_separated_records_have_no_crosstalk(name):
    assert accuracy(name, 32, 0.0, records=200, chunk=100) == 1.0


def test_slots64_refuses_more_than_64_pairs():
    assert accuracy("slots64", 96, 0.0, records=100, chunk=100) is None
    assert accuracy("slots64", 64, 0.0, records=100, chunk=100) is not None


def test_heavy_noise_brings_accuracy_to_chance():
    got = accuracy("phase", 4, 1000.0, records=2000, chunk=500)
    assert abs(got - 1 / 16) < 0.02


def test_same_seed_gives_same_accuracy():
    assert accuracy("bipolar", 16, 1.0, records=500, seed=3) == accuracy("bipolar", 16, 1.0, records=500, seed=3)
