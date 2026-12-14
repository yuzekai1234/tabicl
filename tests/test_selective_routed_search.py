"""Full-memory nearest neighbors and region votes must ignore query neighbors."""

import pytest
import torch

from tabicl._model._metric import MetricMemory
from tabicl._model._regions import Regions
from tabicl._model._routed_search import nearest_keys, region_votes


@pytest.mark.parametrize("cells", [1, 119, 7777])
def test_weighted_leave_one_out(cells):
    g = torch.Generator().manual_seed(127)
    bank = torch.randn(113, 5, generator=g)
    weights = torch.rand(5, generator=g)
    picks = torch.randperm(len(bank), generator=g)[:20]
    query = bank[picks]
    distances = ((query[:, None] - bank).square() * weights).sum(-1)
    distances[torch.arange(len(picks)), picks] = torch.inf
    expected = distances.topk(11, largest=False).indices
    actual = nearest_keys(bank, query, 11, cells, picks, weights)
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError):
        nearest_keys(bank, query, 1, cells, picks[:-1])


@pytest.mark.parametrize("fractional", [True, False])
def test_vote_replicas_and_fixed_scale(fractional):
    g = torch.Generator().manual_seed(81)
    x = torch.randn(211, 7, generator=g)
    y = torch.arange(len(x)) % 4
    query = torch.randn(31, 7, generator=g)
    memory = MetricMemory.fit(x, y, 4, 98, steps=0)
    memory.precision = torch.rand(7, generator=g)
    owner = torch.arange(len(x)) % 2
    layout = Regions(memory, owner, 2, 4, 12)
    membership = torch.randn(len(x), 4, generator=g).softmax(1) if fractional else None
    ref = layout.weights(query, 5, .2, membership)
    for cells in (128, 1 << 12, 1 << 18):
        result = region_votes(memory, owner, query, 2, 4, 5, .2, cells, membership)
        torch.testing.assert_close(result, ref)
        torch.testing.assert_close(result.sum(1), torch.ones(len(query)))
