"""Guided anchors use only the pre-reserved support fold."""

import pytest
import torch

from tabicl._model._anchor_order import reserve, reserved_selection
from tabicl._model._anchor_policy import GUIDED, AnchorPlan, contrast_ratio


def test_reversed_class_means_have_negative_projection():
    x = torch.tensor([[1.], [3.], [-1.], [-3.]])
    y = torch.tensor([1, 0, 0, 1])
    assert contrast_ratio(x, y, 2, torch.tensor([0, 2])) < 0
    torch.testing.assert_close(contrast_ratio(x, y, 2, torch.arange(4)), torch.tensor(1.))


@pytest.mark.parametrize("rule", ["sample", "impact", *GUIDED])
def test_global_information_is_fold_disjoint_and_uses_a_real_control(rule):
    torch.manual_seed(419)
    x = torch.randn(500, 5)
    y = torch.randint(0, 3, (500,))
    probes = reserve(len(y), 124, 71, 98, y.device)
    plan = AnchorPlan.build(x, y, 3, 124, 71, 98, rule)
    assert plan.effective in ("sample", "impact")
    selected, _ = reserved_selection(x, y, 3, 124, 71, 98, plan.effective)
    assert torch.equal(plan.ids, selected)
    x[probes], y[probes] = torch.nan, -1
    other = AnchorPlan.build(x, y, 3, 124, 71, 98, rule)
    assert plan.order == other.order and torch.equal(plan.ids, other.ids)
    assert not torch.isin(plan.ids, probes).any()
