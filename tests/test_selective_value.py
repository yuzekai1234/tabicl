"""Test the leave-one-out deletion scores against explicit recomputation."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._partition import Partition
from tabicl._model._support_value import THINNING, _contest, _contribution, row_value, thin_partition


def test_prediction_change_and_utility_are_exact_for_one_deletion():
    labels = torch.tensor([1, 0, 1, 1, 2, 0])
    ids = torch.tensor([[1, 2, 4, 5], [0, 2, 4, 3]])
    target = labels[:2]
    weight = torch.tensor([1., 1/2, 1/3, 1/4])
    values = _contribution(ids, target, labels, 3, "value")
    gain = _contribution(ids, target, labels, 3, "utility")
    for i in range(len(ids)):
        z = F.one_hot(labels[ids[i]], 3).float()
        full = (weight @ z + 1/3) / (1 + weight.sum())
        for j in range(4):
            w = weight.clone()
            w[j] = 0
            dropped = (w @ z + 1/3) / (1 + w.sum())
            torch.testing.assert_close(values[i, j], (full - dropped).square().sum())
            torch.testing.assert_close(gain[i, j], (full[target[i]] / dropped[target[i]]).log())


@pytest.mark.parametrize("k", [1, 3, 5, 10, 15, 17])
def test_contests_preserve_every_quota_including_absent_classes(k):
    y = torch.tensor([1] * 7 + [3] * 9 + [2])
    picked = torch.randperm(len(y), generator=torch.Generator().manual_seed(51))[:k]
    for score in (torch.ones(len(y)), torch.rand(len(y))):
        out = _contest(y, picked, score, 77)
        assert out.unique().numel() == len(out) == k
        assert torch.equal(y[out].sort().values, y[picked].sort().values)


@pytest.mark.parametrize("rule", THINNING)
def test_sparse_probe_thinning_reuses_full_index_and_preserves_context_counts(rule):
    x, y = torch.randn(120, 3), torch.arange(120) % 4
    plan = Partition.fit(x, y, 4, 4, 20, 3, "cover")
    updated = thin_partition(plan, rule)
    assert updated.layout is plan.layout
    assert updated.ids.unique().numel() == 80
    assert torch.equal(y[updated.ids].sort(1).values, y[plan.ids].sort(1).values)
    assert torch.equal(plan.layout.owner[updated.ids], torch.arange(4)[:, None].expand(4, 20))
    one = row_value(x, y, 4, rule, 42, probes=32)
    two = row_value(x, (y + 2) % 4, 4, rule, 42, probes=32)
    torch.testing.assert_close(one, two)


def test_thinning_rejects_excess_capacity():
    plan = Partition.fit(torch.randn(15, 5), torch.arange(15) % 2, 2, 2, 8, 4, "cover")
    with pytest.raises(ValueError, match="disjoint"):
        thin_partition(plan, "value")
