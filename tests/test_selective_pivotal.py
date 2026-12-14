"""A800: python -m pytest tests/test_selective_pivotal.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_pivotal import _choose, _contest, _systematic, _pivotal, _imbalance, POLICIES
from tabicl._model._anchor_policy import AnchorPlan


def test_pivotal_boundary_and_conditional_mean() -> None:
    a, b = torch.cartesian_prod(torch.arange(1, 11), torch.arange(1, 11)).T
    n = torch.full_like(a, 11)
    pos = _contest(a, b, n, torch.zeros_like(a))
    neg = _contest(a, b, n, torch.ones_like(a))
    for u, v in (pos, neg):
        assert ((u == 0) | (v == 0) | (u == 11) | (v == 11)).all()
        torch.testing.assert_close(u + v, a + b)
    up = (n - a).minimum(b)
    down = a.minimum(n - b)
    torch.testing.assert_close(pos[0] * down + neg[0] * up, a * (up + down))
    torch.testing.assert_close(pos[1] * down + neg[1] * up, b * (up + down))


@pytest.mark.parametrize("size", [1, 2, 3, 7, 89, 198])
def test_per_class_exact_cardinality(size: int) -> None:
    y = torch.arange(size) % 5
    gen = torch.Generator().manual_seed(184)
    code = torch.randint(5, (4, size), generator=gen)
    counts = torch.bincount(y, minlength=6)
    for denom in (1, 2, 4, 8):
        q = counts // denom
        for rule in ("local", "rotate", "distant"):
            rows = _pivotal(code, y, q, gen, rule)
            assert rows.unique().numel() == len(rows)
            torch.testing.assert_close(torch.bincount(y[rows], minlength=6), q)


def test_systematic_every_contiguous_interval() -> None:
    g = torch.Generator().manual_seed(126)
    labels = torch.zeros(83, dtype=torch.long)
    rows = _systematic(torch.arange(83), labels, torch.tensor([17]), g)
    indicator = torch.zeros(84)
    indicator[rows + 1] = 1.
    z = indicator.cumsum(0) - torch.arange(84) * (17 / 83)
    assert z.max() - z.min() < 1. and len(rows) == 17


@pytest.mark.parametrize("d", [1, 7, 14])
def test_same_order_exclusions_and_reproducibility(d: int) -> None:
    g = torch.Generator().manual_seed(760)
    x = torch.randint(12, (1013, d), generator=g).float()
    y = torch.randint(4, (len(x),), generator=g).float()
    y[:6] = 4.
    plan = AnchorPlan.build(x, y, 5, 253, 96, 97, "sample", 2048)
    for mode in POLICIES:
        inputs = (x, y, 5, 253, 96, 97, mode)
        ids, probes = _choose(*inputs)
        assert not len(probes) and not torch.isin(ids, plan.probes).any()
        assert len(torch.unique(ids)) == 253
        torch.testing.assert_close(y[ids], y[plan.ids])
        torch.testing.assert_close(ids, _choose(*inputs)[0])
        assert _imbalance(x, y, 5, ids, plan.probes) >= 0.
        if mode == "sample":
            torch.testing.assert_close(ids, plan.ids)
