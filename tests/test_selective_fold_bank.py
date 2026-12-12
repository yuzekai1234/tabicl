"""Perturb support labels only after freezing the geometry and active IDs."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("c", [2, 4])
def test_excluded_crossfit(monkeypatch, c):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_crossfit import Geometry
    from _selective_fold_bank import RULES, FoldBank, variants

    k, n = 141, 324
    rng = torch.Generator().manual_seed(771)
    u = torch.randn((n, 5), generator=rng)
    labels = torch.randint(c, (n,), generator=rng)
    target = torch.randn((k + 12, 5), generator=rng)
    target[5:8] = target[0]
    target[10] = u[12]
    y = torch.randint(c, (k,), generator=rng)
    geo = Geometry.fit(u, labels, c, 19, "none", steps=0)
    bank = FoldBank.build(geo, target[:k], y)
    ids = torch.arange(k)
    # For small banks the 16 probes include every key.
    comparison = geo.design(target, y, ids, {})
    torch.testing.assert_close(bank.training(ids[:0]), comparison[:k], rtol=1.e-5, atol=1.e-5)
    torch.testing.assert_close(bank.predict(target[k:]), comparison[k:], rtol=1.e-5, atol=1.e-5)
    held = ids[::2]
    changed = y.clone()
    changed[held] = (changed[held] + 1) % c
    alternate = FoldBank.build(geo, target[:k], changed)
    torch.testing.assert_close(bank.training(held), alternate.training(held), rtol=0, atol=0)
    result = dict(variants(geo, target, y))
    assert set(result) == set(RULES) - {"original", "pairedall"}
    for rows in (torch.tensor([0]), torch.tensor([10]), torch.tensor([k - 1])):
        alternative = y.clone()
        alternative[rows] = (y[rows] + 1) % c
        change = dict(variants(geo, target, alternative))
        for name in result:
            torch.testing.assert_close(result[name][rows], change[name][rows], rtol=0, atol=0)
    shorter = dict(variants(geo, target[:-8], y))
    for name, pred in result.items():
        assert pred.shape == (k + 12, c) and torch.isfinite(pred).all()
        torch.testing.assert_close(pred[:-8], shorter[name], atol=2e-5, rtol=2e-5)
