"""Exact agreement agrees with an all-pairs oracle, including unseen categories."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_agreement import agreement_counts, agreement_features


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA"))])
@pytest.mark.parametrize("d", [1, 2, 5, 15])
def test_exact_and_almost_equal_all_pairs(d, device):
    torch.manual_seed(733)
    x = torch.randint(4, (311, d), device=device).float()
    x[2:32] = x[0]
    labels = torch.arange(len(x), device=device) % 4
    q = torch.cat((x[:17], torch.randint(7, (35, d), device=device), x[::17].clone()))
    q[-9:, 0] = -1.5
    counts = agreement_counts(x, labels, q, 4)
    distance = (x[None] != q[:, None]).sum(2)
    for radius, observed in enumerate(counts):
        oracle = (distance <= radius).float() @ F.one_hot(labels, 4).float()
        torch.testing.assert_close(observed, oracle)
    order = torch.randperm(d, device=device)
    perm = torch.randperm(len(x), device=device)
    other = agreement_counts(x[perm][:, order], labels[perm], q[:42, order], 4)
    for alt, full in zip(other, counts):
        torch.testing.assert_close(alt, full[:42])


def test_all_ties_or_no_evidence():
    x = torch.zeros(1049, 7)
    y = torch.arange(len(x)) % 2
    q = torch.ones(3, 7)
    q[0] = 0.
    q[1, :-1] = 0.
    q[2, 0] = -1.
    exact, nearby = agreement_counts(x, y, q, 2)
    torch.testing.assert_close(exact.sum(1), torch.tensor([1049., 0., 0.]))
    torch.testing.assert_close(nearby.sum(1), torch.tensor([1049., 1049., 0.]))
    signal = agreement_features(x, y, q, 2, 648)
    assert torch.isfinite(signal).all() and signal[2].abs().sum() == 0


def test_partial_coordinates_and_quantile_codes():
    torch.manual_seed(67)
    x = torch.randn(357, 16)
    y = torch.arange(len(x)) % 4
    q = torch.randn(25, 16)
    full = agreement_features(x, y, q, 4, 917, 4, 4)
    few = agreement_features(x, y, q[:8], 4, 917, 4, 4)
    torch.testing.assert_close(full[:8], few)
    assert not torch.allclose(full, agreement_features(x, y, q, 4, 917, 4, 4, shuffle=True))
    with pytest.raises(ValueError):
        agreement_counts(x[:3], y, q, 4)
