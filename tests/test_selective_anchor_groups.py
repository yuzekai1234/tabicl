"""No label echo inside added input features."""

import pytest
import torch

from tabicl._model._anchor_groups import RankGroups


@pytest.mark.parametrize("mode", ["zero", "code", "axis", "pair", "joint", "shuffle"])
def test_disjoint_routing_and_query_independence(mode):
    torch.manual_seed(713)
    x = torch.randn(400, 6).round(decimals=1)
    y = torch.randint(3, (400,))
    ids, probes = torch.arange(120), torch.arange(120, 172)
    target = torch.cat((x[:172], torch.randn(42, 6)))
    a = RankGroups.fit(x, y, 3, ids, probes, 17)
    y[:172] = -1
    b = RankGroups.fit(x, y, 3, ids, probes, 17)
    assert len(a.x) == 228 and a.order == b.order
    groups = a.retrieve(target, 120, 3, mode)
    assert groups.shape == (1, 214, 3, 3)
    torch.testing.assert_close(groups[:, :202], b.retrieve(target[:202], 120, 3, mode))
    with pytest.raises(ValueError, match="disjoint"):
        RankGroups.fit(x, y, 3, ids, ids, 17)
