"""Exercise both branches of the MICP sampling control and exact hard routing."""

import pytest
import torch

from tabicl._model._cluster_prompts import ClusterPrompts, centroid_weights
from tabicl._model._regions import Regions


def test_cluster_prompts_use_uniform_members_or_global_nearest_to_center():
    gen = torch.Generator().manual_seed(625)
    x = torch.randn(100, 5, generator=gen) * 0.1
    x[-9:] += 6
    y = torch.arange(len(x)) % 3
    plan = ClusterPrompts.fit(x, y, 3, 2, 112)
    other = ClusterPrompts.fit(x, torch.zeros_like(y), 3, 2, 112)
    selected = plan.select(25)
    assert torch.equal(selected, other.select(25))
    assert torch.equal(selected, plan.select(25))
    owner = plan.layout.owner
    assert torch.bincount(owner).sort().values.tolist() == [9, 91]
    for i, rows in enumerate(selected):
        assert rows.unique().numel() == 25
        if (owner == i).sum() >= 25:
            assert torch.all(owner[rows] == i)
        else:
            d = (plan.layout.index.bank - plan.centers[i]).square().sum(1)
            assert torch.equal(rows, d.argsort()[:25].sort().values)
    hard = plan.weights(x)
    assert torch.equal(hard.argmax(1), owner)
    assert torch.equal(hard.sum(1), torch.ones(len(x)))
    assert torch.equal(plan.weights(x[:1]), hard[:1])
    with pytest.raises(ValueError):
        plan.select(101)
    with pytest.raises(ValueError):
        ClusterPrompts.fit(x, y, 3, 101, 0)


def test_balanced_center_router_splits_mass_among_replicates():
    x = torch.cat((torch.zeros(40, 5), torch.ones(40, 5)))
    y = torch.arange(len(x)) % 2
    layout = Regions.fit(x, y, 2, 2, 4, 5, learned=False)
    weights = centroid_weights(layout, x)
    assert torch.equal(weights[:, :2], weights[:, 2:])
    assert torch.all(weights.sum(1) == 1)
    assert torch.equal(weights[:, :2].argmax(1), layout.owner)
