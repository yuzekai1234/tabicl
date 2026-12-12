"""Preserve K and the disjoint calibration fold under tail-oriented edits."""

import pytest
import torch

from tabicl._model._anchor_floor import class_floor


@pytest.mark.parametrize("minimum", [0, 2, 8, 26, 200])
def test_minimum_edit_class_floor(minimum):
    y = torch.repeat_interleave(torch.arange(5), torch.tensor([156, 35, 15, 7, 4]))
    probes = torch.arange(4, len(y), 9)
    ids = torch.cat([torch.arange(110), torch.tensor([157, 158, 159, 192, 193, 212, 216])])
    ids = ids[~torch.isin(ids, probes)]
    visible = y[~torch.isin(torch.arange(len(y)), probes)]
    before = y[ids].bincount(minlength=5)
    target = visible.bincount(minlength=5).clamp_max(min(minimum, len(ids) // 5))
    actual = class_floor(y.float(), ids, probes, 5, 31, minimum)
    assert len(ids) == len(actual) == len(torch.unique(actual))
    assert not torch.isin(actual, probes).any()
    assert (y[actual].bincount(minlength=5) >= target).all()
    assert (~torch.isin(actual, ids)).sum() == (target - before).clamp_min(0).sum()
    changed = y.clone()
    changed[probes] = 0
    assert torch.equal(actual, class_floor(changed, ids, probes, 5, 31, minimum))
    assert torch.equal(actual, class_floor(4 - y, ids, probes, 5, 31, minimum))
