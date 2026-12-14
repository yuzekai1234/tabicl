"""Check integer accumulator limits, class histograms and end-to-end replay."""

import pytest
import torch

from tabicl._model._anchor_boost import ResidualTables, _aggregate, _fixed, _split
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_leaf import replay


@pytest.mark.parametrize("count", [1024, 32767, 32768, 156311])
def test_fixed_histogram_overflow_and_sign(count):
    terms = torch.tensor([1., -1., .25, 0.]).expand(count, 4)
    q = _fixed(terms, count)
    assert q.dtype == (torch.int32 if count < 32768 else torch.int64)
    addresses = torch.zeros(count, dtype=torch.long)
    data = _aggregate(terms, addresses, 1, stable=True)
    torch.testing.assert_close(data, terms[:1] * count, atol=0., rtol=0.)


def test_histogram_permutation_and_approximation():
    torch.manual_seed(511)
    digits = torch.randint(15, (11, 2049))
    nodes = torch.randint(4, (2049,))
    stats = torch.rand((6, 2049))
    stats[:3] -= .5
    order = torch.randperm(len(nodes))
    test = _split(digits, nodes, stats, 4, 15, 2., True)
    other = _split(digits[:, order], nodes[order], stats[:, order], 4, 15, 2., True)
    torch.testing.assert_close(test, other, atol=0., rtol=0.)
    true = _aggregate(stats.T, nodes, 4, False)
    approx = _aggregate(stats.T, nodes, 4, True)
    torch.testing.assert_close(true, approx, atol=.001, rtol=0.)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="graph replay requires CUDA")
@pytest.mark.parametrize("classes,n", [(2, 8321), (5, 33472)])
def test_order_independent_graph_and_replay(classes, n):
    torch.manual_seed(638)
    x = torch.randn(n, 17, device="cuda")
    y = torch.randint(classes, (n,), device="cuda")
    args = dict(classes=classes, seed=81, stages=(4, 12), depth=5, candidates=7,
                bins=32, sample=8192, stable=True, rate=.3, ridge=3.)
    plain = ResidualTables.fit(x, y, **args)
    first = fit_graph(x, y, **args)
    second = fit_graph(x, y, **args)
    again = replay(first, x, y, 3., .3, stable=True)
    for tree in (plain, second, again):
        torch.testing.assert_close(first.tensors(), tree.tensors(), atol=0., rtol=0.)
