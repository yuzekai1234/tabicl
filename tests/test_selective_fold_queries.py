"""A800: python -m pytest tests/test_selective_fold_queries.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_fold_queries import RULES, _Query, _capture, _folds, _writes
from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_posterior import RowMessage


def _fit(x, y, k, q):
    with _capture() as capture:
        fit = FoldPrior.fit(x[k:-q], y[k:], 3, 31, "none", 2, (x[:k], y[:k]))
    return fit, capture[0]


def _data(binary=False):
    gen = torch.Generator().manual_seed(124)
    k, q = 129, 31
    x = torch.randn(607 + q, 4, generator=gen)
    if binary:
        x = (x > 0).float()
    else:
        x[-q:-q + 6] = x[:6]
    y = torch.randint(3, (607,), generator=gen)
    h = torch.randn(k + q, 8, generator=gen)
    return x, y, h, k, q


@pytest.mark.parametrize("tied", [False, True])
def test_query_mask_has_no_label_path(tied):
    x, y, h, k, q = _data(tied)
    fit, bank = _fit(x, y, k, q)
    query = _Query.prepare(bank, x[-q:])
    if tied:
        torch.testing.assert_close(query.design(bank, y[:0]), bank.predict(x[-q:]))
    for groups in (2, 4):
        a = _folds(bank, query, h, fit.order, groups)[0]
        labels = y.clone()
        labels[a.held] = (labels[a.held] + 1) % 3
        _, other = _fit(x, labels, k, q)
        b = _folds(other, _Query.prepare(other, x[-q:]), h, fit.order, groups)[0]
        torch.testing.assert_close(a.query, b.query, atol=0, rtol=0)
        torch.testing.assert_close(a.active, b.active, atol=0, rtol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_no_change_to_primary_and_isolated_queries(tied):
    x, y, h, k, q = _data(tied)
    fit, bank = _fit(x, y, k, q)

    def apply():
        msg = RowMessage(fit.read(torch.cat((x[:k], x[-q:])), k), k, .5, fold_order=fit.order)
        changes = list(_writes(bank, h[None], x[-q:], msg, 78, {}))
        assert tuple(arm[0] for arm in changes) == RULES
        torch.testing.assert_close(changes[0][1], msg(h[None]))
        for tag, delta, _ in changes[:6]:
            torch.testing.assert_close(delta[:, :k], changes[0][1][:, :k])
        return changes

    original = apply()
    x[-1] += 10.
    h[-1] += 30.
    for (_, u, s), (_, v, z) in zip(original, apply()):
        torch.testing.assert_close(u[:, :-1], v[:, :-1])
        torch.testing.assert_close(s[:-1], z[:-1])


def test_invalid_masks():
    x, y, h, k, q = _data()
    fit, bank = _fit(x, y, k, q)
    query = _Query.prepare(bank, x[-q:])
    for bad in (y[:k], fit.order, torch.tensor([-1]), torch.tensor([k]), torch.tensor([0., 5.])):
        with pytest.raises(ValueError):
            query.design(bank, bad)
    with pytest.raises(ValueError):
        _folds(bank, query, h, fit.order.flip(0)[:-1])
