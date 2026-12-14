"""Moment sufficient statistics, class symmetry and fixed query semantics."""

import pytest
import torch
from torch.nn import functional as F

from tabicl._model._anchor_moments import BASES, MomentMemory, RankBasis


@pytest.mark.parametrize("kind", BASES)
def test_sufficient_statistics_include_every_source_row(kind):
    gen = torch.Generator().manual_seed(801)
    x = torch.randn(519, 8, generator=gen).round(decimals=1)
    y = torch.randint(3, size=(499,), generator=gen)
    table = MomentMemory.fit(x[:499], y, 3, 15, kind, 128, 8, chunk=76)
    z = table.basis.encode(x[:499])
    torch.testing.assert_close(z.mean(0), table.mean, atol=1e-6, rtol=1e-5)
    z = (z.double() - z.double().mean(0))
    target = F.one_hot(y, 3).double()
    gram = z.T @ z / len(y)
    cross = z.T @ (target - target.mean(0)) / len(y)
    for i, coef in enumerate((.04, .4, 4.)):
        eye = torch.eye(len(gram))
        ref = torch.linalg.solve(gram + coef * gram.diagonal().mean().clamp_min(.01) * eye, cross)
        actual = table.weights.view(len(gram), 3, 3)[..., i]
        torch.testing.assert_close(actual.double(), ref, atol=4e-4, rtol=5e-4)
    query = x[499:]
    pred = table.retrieve(query)
    assert pred.shape == (20, 3, 3) and torch.isfinite(pred).all()
    torch.testing.assert_close(pred.mean(1), torch.zeros(20, 3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pred[[3, 8]], table.retrieve(query[[3, 8]]), atol=1e-5, rtol=1e-5)
    swapped = MomentMemory.fit(x[:499], (y + 1) % 3, 3, 15, kind, 128, 8, chunk=76)
    torch.testing.assert_close(pred, swapped.retrieve(query).roll(-1, dims=1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", BASES)
def test_single_unique_constant_feature(kind):
    x, y = torch.ones(60, 1), torch.zeros(60, dtype=torch.long)
    model = MomentMemory.fit(x, y, 3, 12, kind, 32, 8, shuffle=True)
    assert torch.isfinite(model.retrieve(x)).all()
    with pytest.raises(ValueError):
        RankBasis.fit(x, y, 3, 12, kind, 8, 16)
