"""A800: python -m pytest tests/test_selective_budget_blend.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_budget_blend import _mix, _split, _subset
from study_selective_budget_blend import _verify


# ---- No probe labels, values or IDs are supplied to the fitted support bank.
@pytest.mark.parametrize("total", [129, 257, 514])
def test_probe_isolation(total):
    g = torch.Generator().manual_seed(719)
    x = torch.randn(1027, 12, generator=g)
    y = torch.randint(4, (len(x),), generator=g)
    ids, probes = _split(x, y, 4, 12, total, 8, 42)
    assert len(ids) + len(probes) == total and len(probes) == min(42, total // 8)
    rows, plan = _subset(len(y), ids, probes)
    assert not torch.isin(probes, rows).any()
    assert torch.equal(rows[plan.ids], ids) and not len(plan.probes)
    y[probes] = (y[probes] + 1) % 4
    x[probes] = torch.nan
    after, held = _split(x, y, 4, 12, total, 8, 42)
    assert torch.equal(ids, after) and torch.equal(probes, held)
    merged = torch.cat((ids, probes)).sort().values
    all_rows, full = _subset(len(y), merged, probes[:0])
    assert len(all_rows) == len(y) and torch.equal(full.ids, merged)
    with pytest.raises(ValueError):
        _subset(len(y), merged, probes)


# ---- Newton proposals are fitted only on the calibration prefix.
@pytest.mark.parametrize("recipe", ["weight", "temp", "both", "bias", "vary"])
def test_arbitration(recipe):
    g = torch.Generator().manual_seed(119)
    labels = torch.randint(4, (432,), generator=g)
    d = torch.randn(len(labels), 4, generator=g)
    s = F.one_hot(labels, 4).float() * 3
    p = 360
    expected, fit = _mix(d, s, labels[:p], recipe)
    assert torch.isfinite(fit).all()
    short, fit2 = _mix(d[:p + 3], s[:p + 3], labels[:p], recipe)
    torch.testing.assert_close(short, expected[:3])
    torch.testing.assert_close(fit, fit2)
    before = F.cross_entropy(.75 * d[p:] + .25 * s[p:], labels[p:])
    assert F.cross_entropy(expected, labels[p:]) < before
    if recipe == "weight":
        assert 0 < fit.item() <= .75
    equal, zero = _mix(s, s, labels[:p], "weight")
    assert zero.item() == 0 and torch.isfinite(equal).all()


def test_budget_ledger():
    k, p, n, q = 14, 2, 64, 9
    record = dict(
        calls=[1] * 12, support=[k] * 12, summary=[0] * 12, query=[q + p] * 12,
        pairs=[k * k] * 12, query_pairs=[(q + p) * k] * 12, probes=p,
        strategy="sample_fixed", role="anchor", profile="1/4", keys="a", indices="b",
    )
    result = _verify(record, n, q, k)
    assert result["charged_support_updates"] == (k + p) * 12
    with pytest.raises(ValueError):
        _verify(record, n + 6, q, k)
    with pytest.raises(ValueError):
        _verify(record | {"keys": "b"}, n, q, k)
    with pytest.raises(ValueError):
        _verify(record | {"calls": [1, 2]}, n, q, k)
