"""Test the pairing and measurement convention of the ExtraTrees covariance field."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
import torch

import _rars_forest_covariance as cov
from _rars_reg_data import Table
from _rars_reg_sources import _features
from _rars_unified import EvidenceField
import study_rars_covariance as bank


# ---- Verify the mean and Gram against direct per-tree predictions
@pytest.mark.parametrize("c", [2, 5])
def test_tree_votes(c: int) -> None:
    rng = np.random.default_rng(17)
    x, q = rng.normal(size=(53, 7)), rng.normal(size=(14, 7))
    labels = np.arange(len(x)) % (2 if c == 2 else 4)
    mean, delta = bank.votes(x, labels, q, c)
    model = ExtraTreesClassifier(n_estimators=64, n_jobs=1, random_state=123, max_depth=24, max_features="sqrt")
    model.fit(x, labels)
    expected = np.zeros((len(q), c))
    expected[:, model.classes_] = model.predict_proba(q)
    np.testing.assert_array_equal(mean, expected)
    full = np.zeros((len(q), len(model.estimators_), c))
    for j, tree in enumerate(model.estimators_):
        full[:, j, model.classes_] = tree.predict_proba(q)
    centered = full-expected[:, None, :]
    signs = bank._contrast(64, c)
    np.testing.assert_allclose(delta, np.einsum("ijk,jk->ij", centered, signs)/np.sqrt(63), atol=1.e-15)
    if c == 2:
        target = np.einsum("ijk,ljk->il", centered, centered)/63
        np.testing.assert_allclose(delta @ delta.T, target, atol=1.e-15)
    _, single = bank.votes(x, labels, q[:1], c)
    np.testing.assert_allclose(delta[:1], single, atol=1.e-15)


def test_real_tree_units_and_exclusion() -> None:
    rng = np.random.default_rng(7)
    x, query = pd.DataFrame(rng.normal(size=(32, 4))), pd.DataFrame(rng.normal(size=(9, 4)))
    ids = np.arange(8)[::-1].copy()
    y = rng.normal(size=32)*4.4+73.
    table = Table(x, y.copy(), query)
    mean, delta = bank.responses(table, ids, 103)
    y[ids] += 100.
    after = bank.responses(Table(x, y, query), ids, 103)
    for a, b in zip((mean, delta), after, strict=True):
        np.testing.assert_array_equal(a, b)
    tr = np.arange(8, 32)
    source, dest, _ = _features(table, tr, ids)
    a, s = y[tr].mean(), y[tr].std()
    model = ExtraTreesRegressor(n_estimators=96, max_features=4, random_state=103, n_jobs=1)
    model.fit(source, ((y[tr]-a)/s).astype(np.float32))
    values = np.stack([t.predict(dest) for t in model.estimators_], 0)
    np.testing.assert_allclose(mean, model.predict(dest)*s+a, atol=1.e-14)
    np.testing.assert_allclose(delta @ delta.T, np.cov(values*s, rowvar=False), atol=1.e-13)
    _, constant = bank.responses(Table(x, np.ones(32), query), ids, 103)
    assert not constant.any()


# ---- Paired geometry, no query adaptation
def test_dimensions_and_gates() -> None:
    gen = torch.Generator().manual_seed(21)
    h, t, d, m = (torch.randn(43, width, generator=gen) for width in [32, 7, 14, 2])
    order = torch.randperm(31, generator=gen)
    field = EvidenceField(t, order)
    values = cov.coordinates(field, d, m)
    for j, idx in enumerate(order.tensor_split(2)):
        v = values.trace[j]
        torch.testing.assert_close(cov._energy(values.variation[idx]), v[3])
        torch.testing.assert_close(cov._energy(values.mean[idx]), v[3])
        assert 0. < v[2] <= 1. and v[3] <= v[0]
    trace = []
    out = dict(cov.candidates(h, field, m, d, 4., trace))
    assert set(out) == set(cov.BASE)-{"off"} and all(torch.isfinite(z).all() for z in out.values())
    assert trace[0].shape == (3, len(cov.STATS))
    torch.testing.assert_close(out["old"], out["pad"], atol=3.e-6, rtol=1.e-5)
    torch.testing.assert_close(out["separate"], out["old"]+out["structure"])
    partial = dict(cov.candidates(h[:35], EvidenceField(t[:35], order), m[:35], d[:35], 4., []))
    for k, v in partial.items():
        torch.testing.assert_close(v, out[k][:35], rtol=1.e-5, atol=2.e-6)


def test_degenerate_and_bad_panels() -> None:
    order = torch.arange(15)
    h = torch.randn(18, 32)
    field = EvidenceField(torch.zeros(18, 3), order)
    delta = torch.zeros(18, 7)
    out = dict(cov.candidates(h, field, delta[:, :1], delta, 8., []))
    assert all(not z.any() for z in out.values())
    with pytest.raises(ValueError, match="response"):
        cov.coordinates(field, delta[:-1], delta)
    with pytest.raises(ValueError, match="internal"):
        bank._class_key("test", 0)


def test_common_donor_and_reversal() -> None:
    from report_rars_covariance import CONTROLS, _changes, _checks, _comparisons

    trace = torch.tensor([[[1., 3., .5, .75, .75, .15, 64., 10., 7., .5]]*3], dtype=torch.double)
    meta = dict(k=4, n=16, suite="dev", dataset="id", trial=17, q=3)
    assert len(_checks(meta, trace, "classification", 1)) == 3
    trace[0, 2, 2] = .9
    with pytest.raises(ValueError, match="gate"):
        _checks(meta, trace, "classification", 1)
    rows = []
    for mode in ("write", "unfused_vs_locked"):
        for i, arm in enumerate(cov.BASE[1:]):
            rows.append(dict(family="classification", study="covariance", protocol="internal", dataset="one",
                             suite="talent", metric="accuracy", trial=17, repeat=1, contrast=mode, arm=arm,
                             candidate=77.-i*.25, reference=75.))
    data = _comparisons(pd.DataFrame(rows), False, primary="cov", names=cov.BASE[1:], controls=CONTROLS)
    output = _changes(data, "cov", CONTROLS)
    group = output[output.contrast.eq("fixed60")].set_index("arm")
    assert group.loc["cov_write", "gain"] == pytest.approx(1.75)
    assert group.loc["vs_pad", "gain"] == pytest.approx(.25)
    data.loc[data.arm == "cov_write", "candidate"] += .01
    with pytest.raises(ValueError, match="Donor"):
        _changes(data, "cov", CONTROLS)
