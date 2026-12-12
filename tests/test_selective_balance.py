"""Quota preservation and measured per-class error for each exchange pass."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_policy import AnchorPlan


@pytest.mark.parametrize("n,d,c,k", [(99, 1, 2, 16), (400, 19, 4, 67), (523, 6, 8, 262)])
def test_consistent_quotas(monkeypatch, n, d, c, k):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_balance import RULES, choose

    g = torch.Generator().manual_seed(173)
    x = torch.randn(n, d, generator=g)
    x[::4] = 0.
    y = torch.randint(c - 1, (n,), generator=g)
    y[-3:] = c - 1
    base = AnchorPlan.build(x, y, c, k, 12, 128, "sample", 2048)
    quotas = torch.bincount(y[base.ids], minlength=c)
    for rule in RULES:
        ids, probes = choose(x, y, c, k, 12, 128, rule)
        again = choose(x, y, c, k, 12, 128, rule)[0]
        assert torch.equal(ids, again) and len(ids.unique()) == k
        assert not len(probes) and not torch.isin(ids, base.probes).any()
        assert torch.equal(quotas, torch.bincount(y[ids], minlength=c))


@pytest.mark.parametrize("k", [10, 29, 75, 138])
def test_nonincreasing_class_error(monkeypatch, k):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_balance import refine

    gen = torch.Generator().manual_seed(12)
    x = torch.randn(139, 5, generator=gen)
    y = torch.randint(4, (len(x),), generator=gen)
    ids = torch.arange(k)

    def gap(ix: torch.Tensor) -> torch.Tensor:
        hot = torch.nn.functional.one_hot(y, 4).float()
        target = (hot.T @ x) * (hot[ix].sum(0) / hot.sum(0))[:, None]
        return ((hot[ix].T @ x[ix]) - target).square().sum(1)

    last = gap(ids)
    for j in range(1, 7):
        rows = refine(x, y, ids, 4, torch.Generator().manual_seed(3), j)
        actual = gap(rows)
        assert (actual <= last + 2e-5).all()
        last = actual


def test_ordered_draw(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_balance import systematic

    y = torch.arange(3).repeat_interleave(50)
    quotas = torch.tensor([0, 10, 50])
    ids = systematic(y, quotas, torch.arange(150), torch.Generator().manual_seed(11))
    assert torch.equal(torch.bincount(y[ids], minlength=3), quotas)
    assert ((ids[:10] - 50) // 5 == torch.arange(10)).all()
    with pytest.raises(ValueError, match="Quota"):
        systematic(y, quotas + 1, y, torch.Generator())
