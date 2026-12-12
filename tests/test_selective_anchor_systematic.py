"""Check systematic ordering on a disjoint calibration split."""

import pytest
import torch

from tabicl._model._anchor_systematic import ORDERS, _systematic, ordered_plan
from tabicl._model._anchor_policy import AnchorPlan


def test_class_conditional_prefix_counts() -> None:
    gen = torch.Generator().manual_seed(42)
    y = torch.repeat_interleave(torch.arange(4), torch.tensor([33, 10, 7, 1]))
    quota = torch.tensor([0, 1, 2, 3, 4, 5, 6, 33, 34, 43, 46, 47, 48])
    for _ in range(30):
        order = torch.randperm(len(y), generator=gen)
        ids = _systematic(y, quota, order, gen)
        assert len(ids.unique()) == len(quota)
        assert torch.equal(y[ids].bincount(minlength=4), y[quota].bincount(minlength=4))
        chosen = torch.zeros(len(y), dtype=torch.long)
        chosen[ids] = 1
        for c in range(4):
            hit = chosen[order[y[order] == c]]
            signed = torch.cat([torch.zeros(1, dtype=torch.long), (len(hit) * hit - hit.sum()).cumsum(0)])
            assert signed.max() - signed.min() < len(hit)


@pytest.mark.parametrize("method", ORDERS)
def test_order_ignores_calibration_labels_and_features(method: str) -> None:
    gen = torch.Generator().manual_seed(23)
    x = torch.randint(0, 6, (288, 7), generator=gen).float()
    y = torch.randint(0, 3, (288,), generator=gen)
    ref = AnchorPlan.build(x, y, 3, 77, 117, 32, "sample")
    plan = ordered_plan(x, y, 3, 77, 117, 32, method)
    assert torch.equal(ref.probes, plan.probes)
    assert not torch.isin(plan.ids, plan.probes).any()
    assert len(plan.ids.unique()) == 77
    assert torch.equal(y[ref.ids].bincount(), y[plan.ids].bincount())
    y[plan.probes] = 0
    x[plan.probes] = -123
    new = ordered_plan(x, y, 3, 77, 117, 32, method)
    assert torch.equal(new.ids, plan.ids)
