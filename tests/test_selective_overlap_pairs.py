"""A800: python -m pytest tests/test_selective_overlap_pairs.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_clf as bench
import _selective_overlap_pairs as pairs
from study_selective_overlap_pairs import CONTRASTS, _audit, _complete, _summarize, study


def test_match_without_labels():
    x = torch.tensor([[1., 2.], [1., 2.], [0., 3.], [3., 0.], [-0., 1.]])
    query = torch.tensor([[2., 1.], [1., 2.], [0., 3.], [3., 0.], [0., 1.]])
    np.testing.assert_equal(pairs._zones(x, torch.tensor([1, 3]), query, 3), [0, 2, 1, 2, 1])


@pytest.mark.parametrize("mode", ["tied", "allnew", "distinct", "nonew"])
def test_against_all_pairs(mode):
    rng = np.random.default_rng(131)
    n = 77
    z = rng.integers(int(mode == "nonew"), 1 if mode == "allnew" else 3, size=n)
    y = np.arange(n) % 5 == 2
    p = rng.integers(4, size=n) if mode == "tied" else rng.normal(size=n)
    mass, credit = pairs._pairs(y, p, z)
    positive, negative = p[y, None], p[None, ~y]
    value = (positive > negative) + .5 * (positive == negative)
    where = np.maximum(z[y, None], z[None, ~y])
    for i in range(3):
        assert mass[i] == pytest.approx((where == i).mean())
        assert credit[i] == pytest.approx((value * (where == i)).mean())


@pytest.mark.parametrize("c", [2, 3, 8])
def test_decomposition_matches_native(c):
    rng = np.random.default_rng(c)
    n = 111
    y = np.arange(n) % c
    z = rng.integers(3, size=n)
    valid = np.arange(c)
    rows = []
    for i, method in enumerate(("dual", *CONTRASTS)):
        p = rng.integers(7, size=(n, c)).astype(float) + 1
        p /= p.sum(1, keepdims=True)
        pieces = pairs._breakdown(y, valid, p, valid, z)
        ref = bench.metrics(y, valid, p, valid)
        assert sum(pieces[key + "_auc"] for key in pairs.STRATA) == pytest.approx(ref["auc"])
        rows.append(dict(
            suite="longdev", dataset="example", family="example", strict_source=False, row_key="abc",
            split="0", n=20000, q=n, k=5000, profile="1/4", trial=17,
            strategy="dense" if method == "dense" else "sample_" + method,
            assigned="a" * 64, active_sha="a" * 64, **pieces, **ref,
        ))
    frame = pd.DataFrame(rows)
    _audit(frame, frame)
    extra = pd.concat([frame, frame.iloc[[0]].assign(strategy="sample_delta"),
                       frame.iloc[[0]].assign(strategy="sample_global")], ignore_index=True)
    assert len(_audit(frame, extra)) == len(frame)
    with pytest.raises(ValueError):
        _audit(frame, extra.iloc[1:])
    with pytest.raises(ValueError):
        _audit(frame, extra.assign(auc=2.))
    with pytest.raises(ValueError):
        _audit(frame.assign(new_mass=.99), frame)
    table, summary = _summarize(frame)
    for values in (table, summary):
        np.testing.assert_allclose(values.d_auc, sum(values["d_" + key + "_auc"] for key in pairs.STRATA))
        np.testing.assert_allclose(values.d_logloss, sum(values["d_" + key + "_ll"] for key in pairs.STRATA))



def test_full_overlap_coverage():
    grid = pd.DataFrame([
        dict(suite="talent", dataset="unit", row_key="fixed", split="0", strategy=arm)
        for arm in ["dense", *("sample_" + tag for tag in study.MODES)]
    ])
    _complete(grid)
    with pytest.raises(ValueError):
        _complete(grid.iloc[1:])
    with pytest.raises(ValueError):
        _complete(pd.concat([grid, grid.iloc[[0]]]))
