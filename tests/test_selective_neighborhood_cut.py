"""Invariants for balanced support-only neighborhood cuts."""

import pytest
import torch
import torch.nn.functional as F

from tabicl._model._neighborhood_cut import RULES, _evaluate_cuts, _neighbors, neighborhood_partition


@pytest.mark.parametrize("criterion", RULES)
@pytest.mark.parametrize("n,groups,k", [(17, 4, 3), (33, 8, 5), (12, 2, 6), (5, 4, 1)])
def test_neighborhood_partition_budget_and_label_equivariance(criterion, n, groups, k):
    gen = torch.Generator().manual_seed(835)
    x = torch.rand(n, 7, generator=gen)
    y = torch.randint(0, 2, (n,), generator=gen)
    a = neighborhood_partition(x, y, 2, groups, k, 2, criterion)
    b = neighborhood_partition(x, 1 - y, 2, groups, k, 2, criterion)
    assert a.ids.shape == (groups, k)
    assert a.ids.unique().numel() == min(groups * k, n)
    assert torch.all(a.ids.diff(dim=1) > 0)
    counts = torch.bincount(a.layout.owner)
    assert len(counts) == groups and counts.max() - counts.min() <= 1
    assert torch.equal(a.layout.owner, b.layout.owner)
    assert torch.equal(a.ids, b.ids)
    q = torch.rand(7, 7, generator=gen)
    weights = a.layout.weights(q)
    torch.testing.assert_close(weights, torch.cat([a.layout.weights(q[:2]), a.layout.weights(q[2:])]))
    torch.testing.assert_close(weights.sum(1), torch.ones(7))


def test_probe_exclusion_even_with_equal_distance_rows():
    x = torch.ones(33, 4)
    probes = torch.arange(33)
    ids = _neighbors(x, probes)
    assert (ids != probes[:, None]).all()
    assert ids.shape == (33, 32)


def test_cut_cost_prefers_kept_neighbors_and_penalizes_imbalanced_targets():
    left = torch.tensor([[True, True], [True, False], [False, True], [False, False]])
    labels = F.one_hot(torch.tensor([0, 0, 1, 1]), 2).float()
    rows = torch.arange(4)
    near = torch.tensor([[1], [0], [3], [2]])
    torch.testing.assert_close(_evaluate_cuts(left, labels, rows, near, "retain"), torch.tensor([0., 1.]))
    torch.testing.assert_close(_evaluate_cuts(left, labels, rows, near, "prior"), torch.tensor([1., 1.]))
    torch.testing.assert_close(_evaluate_cuts(left, labels, rows, near, "separate"), torch.tensor([-1., 1.]))


@pytest.mark.parametrize("kwargs", [dict(groups=3), dict(k=0), dict(criterion="bad"), dict(width=0)])
def test_reject_invalid_cut_shapes(kwargs):
    args = dict(groups=4, k=5, criterion="retain", seed=0) | kwargs
    with pytest.raises(ValueError):
        neighborhood_partition(torch.randn(32, 7), torch.ones(32), 2, **args)
