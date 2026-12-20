import pytest
import torch

from chordnet import PairFeatures, PairFeaturesConfig, pair_feature_dim


def test_pair_indexing_uses_only_upper_triangle():
    pf = PairFeatures(10, PairFeaturesConfig(dim=8, features="full"))
    assert (pf.idx_i < pf.idx_j).all()
    assert pf.idx_i.numel() == 10 * 9 // 2


@pytest.mark.parametrize("features", ["full", "full_half", "amplitude", "phase", "none"])
def test_feature_dim_and_output_shape(features):
    n = 6
    pf = PairFeatures(n, PairFeaturesConfig(dim=8, features=features))
    feats = pf.pair_features(torch.randn(4, n), torch.randn(4, n))
    assert feats.shape == (4, pair_feature_dim(n, features))
    assert pf(torch.randn(4, n), torch.randn(4, n)).shape == (4, 8)


def test_pair_feature_values():
    pf = PairFeatures(3, PairFeaturesConfig(dim=2, features="full"))
    x = torch.tensor([[1.0, 2.0, 3.0]])
    v = torch.tensor([[0.5, -1.0, 2.0]])
    feats = pf.pair_features(x, v)[0]
    # pairs in order (0,1), (0,2), (1,2)
    amplitude = torch.tensor([2.0, 3.0, 6.0])
    phase = torch.tensor([1 * -1.0 - 2 * 0.5, 1 * 2.0 - 3 * 0.5, 2 * 2.0 - 3 * -1.0])
    assert torch.allclose(feats, torch.cat([x[0], v[0], amplitude, phase]))


def test_gradient_flow():
    pf = PairFeatures(5, PairFeaturesConfig(dim=4, features="full"))
    x = torch.randn(2, 5, requires_grad=True)
    v = torch.randn(2, 5, requires_grad=True)
    pf(x, v).sum().backward()
    assert x.grad.abs().sum() > 0 and v.grad.abs().sum() > 0
    assert pf.proj.weight.grad.abs().sum() > 0


def test_dense_projection_refused_for_large_n():
    with pytest.raises(NotImplementedError, match="scalable"):
        PairFeatures(256, PairFeaturesConfig(dim=8, features="full"))
