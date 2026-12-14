"""Separate calibration labels, resolve ties and respect query independence."""

import pytest
import torch

from tabicl._model._anchor_order import ConditionalOrder, _encode, _ordered_pairs, reserve, reserved_selection


@pytest.mark.parametrize("rule", ["sample", "impact", "spread"])
def test_reserve_before_selection(rule):
    torch.manual_seed(79)
    x = torch.randn(384, 6)
    y = torch.randint(0, 3, (384,))
    ids, probes = reserved_selection(x, y, 3, 192, 17, 48, rule)
    assert len(probes) == 48 and not torch.isin(probes, ids).any()
    x[probes] = torch.nan
    y[probes] = -1
    assert torch.equal(probes, reserve(len(y), 192, 17, 48, y.device))
    same, _ = reserved_selection(x, y, 3, 192, 17, 48, rule)
    torch.testing.assert_close(ids, same)


def test_tie_codes_agree_with_sorted_pairs():
    torch.manual_seed(5)
    x = torch.randint(-5, 2, (101, 5)).float()
    result = _ordered_pairs(x, 3)
    for j in range(5):
        keys = [tuple(v) for v in x[:, [3, j]].tolist()]
        vocabulary = sorted(set(keys))
        expected = torch.tensor([vocabulary.index(key) for key in keys]).float()
        torch.testing.assert_close(result[:, j], expected)


def test_unseen_primary_value_does_not_break_ties():
    x = torch.tensor([[0., -4.], [2., -6.], [2., 6.], [2., 6.]])
    query = torch.tensor([[1., 12.], [2., 3.], [2., 6.]])
    bank, points = _encode(x, query)
    assert bank[0] < points[0] < bank[1] < points[1] < bank[2] == bank[3] == points[2]
    feature = ConditionalOrder(0, 1, .01, .1)
    y = torch.tensor([1, 1, 0, 0])
    terms = feature.terms(x, y, query, 2)
    torch.testing.assert_close({k: v[1:] for k, v in terms.items()}, feature.terms(x, y, query[1:], 2))
