"""Supports cannot depend on production query batching or test labels."""

import pytest
import torch

from tabicl._model._regions import Regions


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("n,k", [(101, 7), (207, 51), (207, 183), (200, 200)])
def test_one_real_context_per_view(groups, n, k):
    torch.manual_seed(81)
    x = torch.randn(n, 5)
    labels = torch.arange(n) % 4
    layout = Regions.fit(x, labels, 4, groups, 4, 67)
    owned = torch.bincount(layout.owner)
    assert owned.max() - owned.min() <= 1
    selected = layout.select(k)
    other = Regions.fit(x, (labels + 1) % 4, 4, groups, 4, 67)
    assert selected.shape == (4, k)
    assert torch.equal(selected, other.select(k))
    for v, rows in enumerate(selected):
        assert len(rows.unique()) == k and rows.min() >= 0 and rows.max() < n
        assert (layout.owner[rows] == v % groups).sum() >= min(owned[v % groups], k - k // 8)
    weights = layout.weights(x[:11])
    torch.testing.assert_close(weights.sum(1), torch.ones(11))
    torch.testing.assert_close(weights[5:6], layout.weights(x[5:6]))
    assert torch.equal(selected, layout.select(k))


def test_region_responsibilities_and_invalid_group_counts():
    x = torch.cat((torch.zeros(40, 3), torch.ones(40, 3)))
    y = torch.arange(80) % 2
    regions = Regions.fit(x, y, 2, 2, 4, 193, learned=False)
    assert regions.owner[0] != regions.owner[-1]
    weights = regions.weights(x[[0, -1]], uniform=0)
    torch.testing.assert_close(weights[:, :2], weights[:, 2:])
    assert weights[0, regions.owner[0]] == 0.5
    assert weights[1, regions.owner[0]] == 0
    for groups in (0, 3, 8):
        with pytest.raises(ValueError):
            Regions.fit(x, y, 2, groups, 4, 3)
