"""Fixed-budget rare label coverage and correction tests."""

import pytest
import torch

from tabicl._model._partition import Partition
from tabicl._model._rare_allocation import reserve_rare


@pytest.mark.parametrize("k", [40, 60, 99, 100, 129])
@pytest.mark.parametrize("copies", [1, 2, 4])
def test_rare_reserve_never_exceeds_capacity_or_removes_known_tail_rows(k, copies):
    gen = torch.Generator().manual_seed(91)
    y = torch.tensor([0, 1] * 188 + [2] * 15 + [3] * 9)
    x = torch.randn(400, 5, generator=gen)
    orig = Partition.fit(x, y, 4, 4, k, 84, "cover")
    result = reserve_rare(orig, copies)
    assert result.plan.layout is orig.layout
    assert result.plan.ids.shape == orig.ids.shape
    for i, selected in enumerate(result.plan.ids):
        prior = orig.ids[i]
        assert torch.isin(prior[y[prior] >= 2], selected).all()
        assert selected.unique().numel() == k
        assert int((y[selected] >= 2).sum()) <= max(int((y[prior] >= 2).sum()), int(.25 * k))
        if copies == 4 and k >= 96:
            assert (y[selected] >= 2).sum() == 24
        after = torch.bincount(y[selected], minlength=4).float()
        before = torch.bincount(y[prior], minlength=4).float()
        torch.testing.assert_close((after + .5) * result.adjustment[i].exp(), before + .5)


def test_no_scarce_classes_preserves_exact_support():
    p = Partition.fit(torch.rand(100, 2), torch.arange(100) % 3, 3, 2, 35, 4, "cover")
    allocated = reserve_rare(p, 2)
    assert allocated.plan is p
    assert allocated.adjustment.abs().sum() == 0
    with pytest.raises(ValueError):
        reserve_rare(p, 3)
