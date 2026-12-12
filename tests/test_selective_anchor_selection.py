"""Check support-only stratification and repeatability at small budgets."""

import pytest
import torch

from tabicl._model._anchor_selection import SELECTORS, _strata, select_anchors, support_bank


def test_support_layout_ignores_dummy_queries():
    x = torch.randint(0, 3, (21, 593)).float()
    y = torch.arange(593) % 2
    padded = torch.cat((x, torch.randn(21, 13)), dim=1)
    first = support_bank(x.T, y, 2, 42)
    second = support_bank(padded.T[:len(y)], y, 2, 42)
    assert first.bank.stride() == second.bank.stride()
    assert torch.equal(first.bank, second.bank)


@pytest.mark.parametrize("k", [1, 3, 13, 64, 129, 257])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_same_counts_for_all_anchor_rules(k, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    g = torch.Generator().manual_seed(66)
    z = torch.randn(257, 9, generator=g).round().to(device)
    labels = torch.tensor([0] * 201 + [1] * 48 + [2] * 7 + [3], device=device)
    ref = select_anchors(z, labels, 4, k, 89, "sample")
    for method in SELECTORS:
        ids = select_anchors(z, labels, 4, k, 89, method)
        torch.testing.assert_close(ids, select_anchors(z, labels, 4, k, 89, method))
        assert ids.unique().numel() == len(ids) == k
        assert torch.equal(torch.bincount(labels[ids]), torch.bincount(labels[ref]))


def test_contest_retains_one_per_quantile_even_when_importance_is_monotone():
    y = torch.tensor([1] * 64 + [0] * 64)
    x = torch.arange(128)
    result = _strata(y, x[::8], x, x.float(), torch.Generator().manual_seed(77))
    assert torch.equal(result, x[7::8])
