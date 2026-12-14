"""Check rank-window influence by actually deleting every alternative neighbor."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._axis_evidence import axis_evidence
from tabicl._model._axis_regions import ordered_partition
from tabicl._model._order_value import _intervals, order_value
from tabicl._model._partition_plan import build_partition


@pytest.mark.parametrize("ties", [True, False])
def test_same_as_all_deletions(ties):
    x = torch.linspace(-2, 2, 35)
    x[-1] = 1e6
    if ties:
        x = x.round()
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(153))]
    y = torch.arange(len(x)) % 3
    layout = ordered_partition(x[:, None], y, 3, 2, 14, 7, 0).layout
    expected = torch.zeros(len(x))
    rows = torch.arange(len(x))
    for width in (4, 11, 35):
        begin, end = _intervals(layout.ordered, width)
        for i, original in enumerate(layout.rank):
            pool = layout.rank[begin[i]:end[i]]
            pool = pool[pool != original]
            assert len(pool) and torch.isin(rows[x == x[original]], torch.cat((pool, original.view(1)))).all()
            assert torch.isin(rows[torch.isin(x, x[pool]) & (rows != original)], pool).all()
            counts = torch.bincount(y[pool], minlength=3) + 1. / 3
            deleted = counts[None] - F.one_hot(y[pool], 3)
            expected[pool] += (counts / (len(pool) + 1) - deleted / len(pool)).square().sum(1)
    torch.testing.assert_close(order_value(layout, (4, 11, 35)), expected, atol=1e-6, rtol=1e-5)


def test_ties_control_rank_gate():
    x = torch.randn(2048, 4, generator=torch.Generator().manual_seed(173))
    y = ((x[:, 2] * 16).sin() > 0).long()
    profile = axis_evidence(x, y, 2, 93)
    assert profile.prefer_order("gate_continuous")
    tied = replace(profile, tie_rate=0.25)
    assert not tied.prefer_order("gate_continuous") and tied.prefer_order("gate_resolved")
    assert not replace(profile, tie_rate=0.5).prefer_order("gate_resolved")
    a = build_partition(x, y, 2, 2, 900, 93, "cover", "gate_continuous", "matched")
    b = build_partition(x, y, 2, 2, 900, 93, "cover", "gate_continuous", "random")
    for first, second in zip(a.ids, b.ids):
        assert torch.equal(torch.bincount(y[first]), torch.bincount(y[second]))
    assert a.ids.unique().numel() == a.ids.numel() == 1800
