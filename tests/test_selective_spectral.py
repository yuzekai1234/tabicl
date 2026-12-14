"""A800: python -m pytest tests/test_selective_spectral.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_spectral import _Map, _Stats, _scores, _center, RIDGE, RULES
from tabicl._model._anchor_fold import FoldBank, FoldGeometry


# ---- Compare to a tiny explicit dual KRR reference, never used by the reader.
@pytest.mark.parametrize("rank", [0, 32, 128])
def test_streaming_ridge_matches_dual(rank):
    g = torch.Generator().manual_seed(762)
    x = torch.randn(124, 7, generator=g)
    labels = torch.randint(4, (len(x),), generator=g)
    mapping = _Map.make(torch.rand(x.size(1), generator=g), 41, rank)
    fit = _Stats.fit(x, labels, 5, mapping, 27)
    phi = mapping.apply(x).double()
    mean = phi.mean(0)
    phi -= mean
    y = F.one_hot(labels, 5).double()
    p = y.mean(0)
    identity = torch.eye(len(phi), dtype=phi.dtype)
    query = torch.randn(14, x.size(1), generator=g)
    raw = mapping.apply(query).double() - mean
    expected = []
    for penalty in RIDGE:
        scale = phi.square().sum() / phi.size(1)
        dual = torch.linalg.solve(phi @ phi.T + penalty * scale * identity, y - p)
        z = ((raw @ phi.T @ dual) / p.clamp_min(.03)).clamp(-12., 12.)
        expected.append(_center(z.float()))
    torch.testing.assert_close(fit.read(query, 3), torch.stack(expected, 2), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fit.read(query)[:3], fit.read(query[:3]))


def test_constant_and_invalid_map():
    with pytest.raises(ValueError):
        _Map.make(torch.ones(7), 0, 14)
    x = torch.zeros(150, 9)
    mapping = _Map.make(torch.ones(9), 10, 32)
    fit = _Stats.fit(x, torch.arange(150) % 3, 3, mapping)
    actual = fit.read(x[:3])
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual) == 0


def test_held_half_scores_ignore_own_labels():
    gen = torch.Generator().manual_seed(127)
    x = torch.randn(527, 6, generator=gen)
    y = torch.randint(4, (len(x),), generator=gen)
    k = 157
    order = torch.randperm(k, generator=gen)
    q = torch.randn(8, x.size(1), generator=gen)
    geo = FoldGeometry.fit(x[k:], y[k:], 4, 127, "wide", 0, False)
    a = _scores(FoldBank.build(geo, x[:k], y[:k]), order, q, rank=16)
    held = order.tensor_split(2)[0]
    y[held] = (y[held] + 1) % 4
    b = _scores(FoldBank.build(geo, x[:k], y[:k]), order, q, rank=16)
    assert list(a) == list(RULES)
    for tag in a:
        torch.testing.assert_close(a[tag][held], b[tag][held])
