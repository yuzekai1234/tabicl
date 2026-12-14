"""Capped power quota feasibility, representativeness and invariance."""

import pytest
import torch

from tabicl._model._anchor_allocation import _apportion, power_quota


@pytest.mark.parametrize("power", [0., .25, .5, .75, 1.])
def test_power_quota_integer_feasibility(power):
    for counts in ([1, 2, 6], [0, 7, 0, 27], [8, 8, 8, 8], [70, 31, 16, 9, 2]):
        for k in range(sum(m > 0 for m in counts), sum(counts) + 1):
            q = _apportion(counts, k, power)
            assert sum(q) == k
            assert all(int(m > 0) <= v <= m for v, m in zip(q, counts))
    with pytest.raises(ValueError):
        _apportion([3, 3, 3], 2, power)


def test_water_filling_known_values():
    assert _apportion([100, 25], 45, .5) == [30, 15]
    assert _apportion([100, 25], 45, 1.) == [36, 9]
    assert _apportion([100, 25, 25], 90, 0.) == [40, 25, 25]


@pytest.mark.parametrize("power", [0., .25, .5, .75, 1.])
def test_power_quota_probe_independence_and_minimum_changes(power):
    y = torch.repeat_interleave(torch.arange(5), torch.tensor([156, 35, 15, 7, 4]))
    probes = torch.arange(4, len(y), 9)
    ids = torch.cat([torch.arange(110), torch.tensor([157, 158, 159, 192, 193, 212, 216])])
    ids = ids[~torch.isin(ids, probes)]
    counts = y[~torch.isin(torch.arange(len(y)), probes)].bincount()
    target = torch.tensor(_apportion(counts.tolist(), len(ids), power))
    actual = power_quota(y, ids, probes, 5, 31, power)
    assert len(ids) == len(actual) == len(torch.unique(actual))
    assert not torch.isin(actual, probes).any()
    assert torch.equal(y[actual].bincount(minlength=5), target)
    assert (~torch.isin(actual, ids)).sum() == (target - y[ids].bincount(minlength=5)).clamp_min(0).sum()
    y[probes] = 0
    assert torch.equal(actual, power_quota(4 - y, ids, probes, 5, 31, power))
