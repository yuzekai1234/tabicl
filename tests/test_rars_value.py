"""Checks for scripts/study_rars_value.py. Run on A800 with scripts and src on PYTHONPATH.

    python -m pytest -q tests/test_rars_value.py

All fits below are ephemeral small-dataset evaluations with a frozen ICL model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("catboost")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="RARS evaluation runs on the designated A800")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _rars_value_access as access
from _rars_value_fit import calibrate
from _rars_value_read import Work
from _rars_value_selection import select
from _rars_value_write import Head, _scale, components, decode, encoded
from study_rars_value import receiver_order


def _sample(n: int = 243, c: int = 4) -> tuple:
    gen = torch.Generator(device="cuda").manual_seed(4701)
    a = torch.randn(n + 19, 7, generator=gen, device="cuda")
    a[:, 0] = a[:, 0].round()
    y = torch.arange(n, device="cuda") % c
    ids = select(a[:n], y, 812)
    order = receiver_order(ids.ids, 812)
    return a[:n], y, a[n:], ids, order


@pytest.mark.parametrize("n", [241, 242, 243, 244])
def test_nested_support(n):
    x, y, _, choice, order = _sample(n)
    ids = choice.ids
    assert len(ids) == (n + 3) // 4
    assert (ids[1:] > ids[:-1]).all()
    assert torch.equal(torch.bincount(y[ids]), torch.bincount(y[choice.initial]))
    assert choice.discrepancy_change <= 0
    assert torch.equal(ids, select(x, y, 812).ids)
    prev = ids
    for rows, size in zip(access.scopes(ids, n, 812).values(), (len(ids), (n + 1) // 2, n)):
        assert len(rows) == size
        assert torch.equal(rows[torch.searchsorted(rows, prev)], prev)
        active = torch.searchsorted(rows, ids)
        assert torch.equal(rows[active], ids)
        for fit, cal, recv, extra in access.fold_indices(active, order, len(rows)):
            used = torch.cat((fit, active[cal], active[recv]))
            assert len(torch.unique(used)) == len(used) == size
            assert torch.isin(extra, fit).all()
        prev = rows


def test_code_and_decoder():
    for c in range(11, 101):
        y = torch.arange(c, device="cuda")
        pairs = [(SimpleNamespace(y=y.float()), y)] * 2
        maps = encoded(pairs, y, c)
        a, b = (mapping for _, mapping in maps)
        assert len((a * 10 + b).unique()) == c
        assert a.unique().numel() == b.unique().numel() == 10
        assert torch.equal(pairs[0][0].y, y.float())
        assert all(torch.equal(t.y, m.float()) for t, m in maps)
    torch.manual_seed(987)
    z = torch.randn(9, 100, device="cuda")
    views = [Head(t, m, None, None) for t, m in maps]
    marginal = [v.project(z.softmax(1)).log() for v in views]
    got = decode(views, marginal, z, .60)
    torch.testing.assert_close(got.softmax(1), z.softmax(1), rtol=1.e-5, atol=1.e-6)


def test_main_receiver_label_blindness():
    _, y, q, choice, order = _sample()
    ids = choice.ids
    target, c = y[ids], 4
    u = y[~torch.isin(torch.arange(len(y), device="cuda"), ids)]
    gen = torch.Generator(device="cuda").manual_seed(771)
    a, b, n = [[torch.randn(size, c, d, device="cuda", generator=gen) for d in (3, 2, 1)]
               for size in (len(ids) + len(q), len(u), len(q))]
    pair = calibrate(target, u, order, a, b, n)
    for recv in order.tensor_split(2):
        changed = target.clone()
        changed[recv] = (target[recv] + 1) % c
        # The query-only measurement on N may depend on changed labels. It cannot touch A.
        other = calibrate(changed, u, order, a, b, [v + 3. * v.square() for v in n])
        for x, z in ((pair.active, other.active), (pair.population, other.population), (pair.combine(), other.combine())):
            assert torch.equal(x.logits[recv], z.logits[recv])
            assert torch.equal(x.parts[recv], z.parts[recv])
        assert not torch.equal(pair.combine().logits[len(ids):], other.combine().logits[len(ids):])


@pytest.mark.parametrize("tag", ["p25", "p50", "p100"])
def test_scope_receiver_label_blindness(tag):
    x, y, q, choice, order = _sample()
    scope = access.scopes(choice.ids, len(x), 812)[tag]
    active = torch.searchsorted(scope, choice.ids)
    x, y = x[scope], y[scope]
    for k, split in enumerate(access.fold_indices(active, order, len(scope))):
        recv = split[2]
        changed = y.clone()
        changed[active[recv]] = (changed[active[recv]] + 1) % 4
        results = []
        for label in (y, changed):
            bill = Work()
            final = access._measure(x, label, q, 4, 812, bill)
            s, m, last = access.fold_response(x, label, q, active, split, 4, 812, final, bill, {}, k)
            assert bill.extra.fits == bill.boost.fits == 2
            results.append((s, m, last))
        for j in (0, 1):
            torch.testing.assert_close(results[0][j], results[1][j], rtol=2.e-5, atol=2.e-5)
        assert not torch.equal(results[0][2], results[1][2])


def test_output_invariant_to_outside_rows():
    x, y, q, choice, order = _sample()
    ids = choice.ids
    allowed = access.scopes(ids, len(x), 812)["p50"]
    left = ~torch.isin(torch.arange(len(x), device="cuda"), allowed)
    pos = torch.searchsorted(allowed, ids)
    one = access._one(x[allowed], y[allowed], q, pos, order, 4, 812)
    x[left] = float("nan")
    y[left] = -100
    two = access._one(x[allowed], y[allowed], q, pos, order, 4, 812)
    for field in ("z", "m", "out"):
        torch.testing.assert_close(one[field], two[field], rtol=2.e-5, atol=2.e-5)


def test_no_query_statistics_or_collapsed_effect():
    _, y, q, choice, order = _sample()
    k, c = len(order), 4
    gen = torch.Generator(device="cuda").manual_seed(781)
    field = torch.randn(k + len(q), c, 7, device="cuda", generator=gen)
    p = torch.randn(k + len(q), c, device="cuda", generator=gen).softmax(1)
    book = torch.randn(c, 64, device="cuda", generator=gen)
    h = Head(SimpleNamespace(c=4), torch.arange(4, device="cuda"), None, None)
    h.dictionary = lambda: book - book.mean(0)
    a, b = components(h, y[choice.ids], p, field, order)
    assert a.norm() > 0 and b.norm() > 0
    field[-1] *= -2.
    p[-1] = p[-1].roll(1)
    m, n = components(h, y[choice.ids], p, field, order)
    assert torch.equal(a[:-1], m[:-1]) and torch.equal(b[:-1], n[:-1])
    ref = torch.ones_like(a)
    rescaled = _scale(a, ref, order)
    for group in order.tensor_split(2):
        torch.testing.assert_close(rescaled[group].norm(), ref[group].norm())


def test_missing_classes_and_constant_observations():
    # A 25% fold of a high-cardinality task can miss classes, even if A is complete.
    x = torch.zeros(24, 4, device="cuda")
    y = torch.zeros(24, dtype=torch.long, device="cuda")
    work = Work()
    fields = access._measure(x, y, x[:4], 12, 812, work)
    assert all(torch.isfinite(v).all() and v.shape[:2] == (4, 12) for v in fields)
    assert work.boost.fits == work.extra.fits == 0
