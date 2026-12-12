"""The rank index must use support continuity only, with deterministic ties."""

import pytest
import torch

from tabicl._model._axis_regions import AXIS_RULES, AxisRegions, axis_partition, column_scale_gain
from tabicl._model._partition import Partition


def _periodic():
    g = torch.Generator().manual_seed(53)
    x = torch.randn(4096, 7, generator=g)
    time = torch.randperm(4096, generator=g)
    x[:, 2] = time / 4096.
    return x, time // 64 % 2


def test_column_probe_finds_nonmonotone_local_pattern():
    x, y = _periodic()
    level, detail = column_scale_gain(x, y, 2, 44)
    assert level.argmax() == 2 and detail.argmax() == 2
    assert detail[2] > .3
    swapped = column_scale_gain(x, 1 - y, 2, 44)
    torch.testing.assert_close(detail, swapped[1])


@pytest.mark.parametrize("rule", AXIS_RULES)
def test_intervals_are_formed_once_and_route_each_query_independently(rule):
    x, y = _periodic()
    plan = axis_partition(x, y, 2, 4, 923, 12, rule)
    assert plan.ids.unique().numel() == 923 * 4
    query = x[:21].clone()
    weights = plan.layout.weights(query)
    torch.testing.assert_close(weights.sum(1), torch.ones(len(query)))
    torch.testing.assert_close(weights[4:9], plan.layout.weights(query[4:9]))
    if rule != "axis_euclidean":
        assert isinstance(plan.layout, AxisRegions) and plan.layout.column == 2
        assert torch.equal(plan.layout.owner, torch.floor(x[:, 2] * 4).long())


def test_tie_group_spanning_all_regions_shares_mass_and_fallback_uses_pca():
    x, y = torch.ones(256, 2), torch.arange(256) % 2
    rank = axis_partition(x, y, 2, 4, 48, 10, "axis_local")
    weights = rank.layout.weights(torch.tensor([[1., 1.], [-3., -3.], [9., 9.]]), uniform=0.)
    torch.testing.assert_close(weights[0], torch.full((4,), .25))
    assert weights[1, 0] == 1 and weights[2, -1] == 1
    guarded = axis_partition(x, y, 2, 4, 48, 10, "axis_adaptive")
    base = Partition.fit(x, y, 2, 4, 48, 10, "cover")
    assert torch.equal(guarded.ids, base.ids)
    with pytest.raises(ValueError):
        axis_partition(x, y, 2, 3, 48, 10, "axis_local")
