"""RARS regression invariants. On A800 use PYTHONPATH=src:.:scripts:_tmp_scripts/vendor."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_data import CHECKPOINT, Table, digest_ids, score, seed_for
from _rars_reg_model import Frozen, select_rows, stages, views
from tabicl import TabICLRegressor


# ---- Split, draw and query independence
def _example(n: int = 151, q: int = 61) -> Table:
    rng = np.random.default_rng(23)
    frame = pd.DataFrame(rng.normal(size=(n + q, 6)), columns=list("abcdef"))
    frame.loc[::13, "b"] = np.nan
    frame["g"] = pd.Categorical(rng.choice(["a", "b", "c"], n + q))
    frame["flat"] = 1.0
    y = (3 * frame["a"] + frame["c"] ** 2 - frame["f"] + 100).to_numpy()[:n]
    return Table(frame.iloc[:n], y, frame.iloc[n:])


@pytest.mark.parametrize("n", [8, 15, 20, 39, 400, 1023])
def test_draw(n):
    y = np.arange(n, dtype=float)
    k = (n + 3) // 4
    ids = select_rows(y, k, 17)
    assert len(np.unique(ids)) == len(ids) == k
    edges = np.arange(k + 1) * n // k
    assert np.all((ids >= edges[:-1]) & (ids < edges[1:]))
    assert digest_ids(ids) != digest_ids(ids[::-1])
    assert np.array_equal(ids, select_rows(y, k, 17))
    assert not np.array_equal(ids, select_rows(y, k, 71))
    assert len(np.unique(select_rows(y * 0, k, 17))) == k


def test_score():
    assert score(np.array([2, 3]), np.array([1., 4.])) == dict(rmse=1, mae=1, r2=1 - 1 / 2.25)
    with pytest.raises(ValueError):
        score(np.array([np.nan]), np.array([1.]))


def test_subset_does_not_fit_on_omitted_rows():
    t = _example()
    ids = select_rows(t.y, 38, seed_for("draw", 17))
    other = np.setdiff1d(np.arange(len(t.y)), ids)
    x, y = t.x.copy(), t.y.copy()
    x.loc[other, "a"] = 1e8
    y[other] = 1e10
    v, = views(t, ids, device="cpu")
    w, = views(Table(x, y, t.query), ids, device="cpu")
    assert torch.equal(v.x, w.x) and torch.equal(v.y, w.y)
    assert v.mean == w.mean and v.scale == w.scale


# ---- Compare the measured path to the native estimator and the brute-force localized head
@pytest.mark.skipif(not torch.cuda.is_available() or not CHECKPOINT.is_file(), reason="A800 checkpoint")
def test_frozen_regression_parity():
    t = _example()
    engine = Frozen(precision="fp32")
    assert not engine.model.training and all(not p.requires_grad for p in engine.model.parameters())
    ids = np.arange(len(t.y))
    view, = views(t, ids)
    ctx = engine.encode(view)
    actual = ctx.predict()
    model = TabICLRegressor(model_path=CHECKPOINT, allow_auto_download=False, use_amp=False,
                            use_fa3=False, n_estimators=1, device="cuda", n_jobs=2)
    expected = model.fit(t.x, t.y).predict(t.query)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
    assert all(v > 0 for v in stages(ctx.bill).values())
    with torch.no_grad():
        local, cost = ctx.localized()
        assert cost["search"] == 2 * len(t.y) * len(t.query) * ctx.hidden.size(-1)
        a = torch.nn.functional.normalize(ctx.hidden[0, :ctx.k], dim=1)
        q = torch.nn.functional.normalize(ctx.hidden[0, ctx.k:], dim=1)
        matches = (q @ a.T).topk(32, sorted=False).indices
        head = engine.model.icl_predictor
        for i in (0, 2, 8):
            idx = matches[i]
            rows = torch.cat((ctx.hidden[:, idx], ctx.hidden[:, ctx.k+i:ctx.k+i+1]), dim=1)
            raw = head._icl_predictions(rows, ctx.view.y[idx][None])
            expected = view.restore(engine.model.quantile_dist(raw[:, -1]).quantiles.mean(-1))
            np.testing.assert_allclose(local[i], expected[0], atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or not CHECKPOINT.is_file(), reason="A800 checkpoint")
def test_batch_and_support_boundaries():
    t = _example(n=39, q=541)
    engine = Frozen(precision="fp32")
    view, = views(t, np.arange(39))
    ctx = engine.encode(view)
    plain, (local, _) = ctx.predict(), ctx.localized()
    other = Table(t.x, t.y, t.query.iloc[:11])
    reduced, = views(other, np.arange(39))
    small = engine.encode(reduced)
    np.testing.assert_allclose(small.predict(), plain[:11], rtol=0, atol=2e-4)
    np.testing.assert_allclose(small.localized()[0][:11], local[:11], rtol=0, atol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available() or not CHECKPOINT.is_file(), reason="A800 checkpoint")
def test_noninterference_same_shape():
    t = _example(n=89, q=128)
    ids = np.arange(89)
    changed = t.query.copy()
    changed.iloc[11:, :5] = 4000
    engine = Frozen()
    predictions = []
    for tab in (t, Table(t.x, t.y, changed)):
        view, = views(tab, ids)
        ctx = engine.encode(view)
        predictions.append((ctx.predict(), ctx.localized()[0]))
    for a, b in zip(*predictions):
        np.testing.assert_allclose(a[:11], b[:11], atol=1e-6, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or not CHECKPOINT.is_file(), reason="A800 checkpoint")
@pytest.mark.parametrize("count", [8, 32])
def test_native_ensemble(count):
    """Match reference predictions, including the finite Latin-square cap."""
    table = _example()
    engine = Frozen()
    predictions = []
    for view in views(table, np.arange(len(table.y)), count=count):
        predictions.append(engine.encode(view).predict())
    native = TabICLRegressor(model_path=CHECKPOINT, allow_auto_download=False, use_amp=False,
                             use_fa3=False, n_estimators=count, device="cuda", n_jobs=2)
    native.fit(table.x, table.y)
    expected = native.predict(table.query)
    assert len(predictions) == min(count, 2 * native.ensemble_generator_.n_features_in_)
    np.testing.assert_allclose(np.mean(predictions, axis=0), expected, atol=1e-4, rtol=1e-5)


# ---- Leakage checks do not need a checkpoint
def test_calibration_ignores_own_fold():
    from _rars_reg_reader import _combine

    gen = torch.Generator().manual_seed(30)
    values = torch.randn(61, 6, generator=gen, dtype=torch.float64)
    y = .7 * values[:45, 0] + .3 * values[:45, 1]
    order = torch.randperm(len(y), generator=gen)
    z, weights = _combine(values, y, order)
    assert weights.min() >= 0 and weights.sum() == pytest.approx(1.)
    for fold in order.tensor_split(2):
        changed = y.clone()
        changed[fold] += 1e5
        new, _ = _combine(values, changed, order)
        torch.testing.assert_close(z[fold], new[fold], atol=0., rtol=0.)
    bad = values.clone()
    bad[47:] += 1e6
    new, _ = _combine(bad, y, order)
    torch.testing.assert_close(z[:47], new[:47], atol=0., rtol=0.)


def test_risk_and_disagreement():
    from _rars_reg_reader import Evidence, fuse

    data = Evidence(torch.zeros(7), torch.arange(4), np.ones(3), np.array([0., 1., 10.]), 1., {}, {})
    p = np.zeros(3)
    add, weight = fuse(p, np.ones(3), data)
    assert 0. < weight[2] < weight[1] < weight[0] < 1.
    np.testing.assert_array_equal(add, weight)
    cautious, _ = fuse(p, np.zeros(3), data)
    assert np.all(np.isfinite(cautious)) and np.max(cautious) < 1e-15


def test_split_only_loader_blocks_test_outcomes():
    from _rars_reg_data import Task, load

    for suite in ("tabarena", "talent"):
        with pytest.raises(ValueError, match="independent scorer"):
            load(Task(suite, "unused", "test", 400))


def test_nonnegative_weights_exact_signal_and_degeneracy():
    from _rars_reg_reader import _weights

    y = torch.linspace(-1., 1., 40, dtype=torch.float64)
    estimates = torch.stack([y, y, -y, y * 0], 1)
    w = _weights(estimates, y)
    torch.testing.assert_close(w, y.new_tensor([.5, .5, 0., 0.]))
    tied = _weights(estimates * 0., y * 0.)
    torch.testing.assert_close(tied, torch.full_like(tied, .25))


def test_full_evidence_is_cross_fitted_and_query_local():
    pytest.importorskip("catboost")
    from _rars_reg_reader import evidence

    table = _example(n=89, q=16)
    ids = select_rows(table.y, 23, 13)
    base = evidence(table, ids, 13, device="cpu")
    assert base.scores.shape == (39,) and np.isfinite(base.refit).all()
    assert base.costs["omitted"]["matmul"] > 0 and base.costs["refit"]["solve"] > 0
    assert base.costs["omitted"]["eigen"] > 0 and base.costs["omitted"]["triangular"] > 0
    # Keep ids fixed. The sampler itself intentionally stratifies on training labels.
    for held in base.order.tensor_split(2):
        changed = table.y.copy()
        changed[ids[held.numpy()]] -= 3e4
        alt = evidence(Table(table.x, changed, table.query), ids, 13, device="cpu")
        torch.testing.assert_close(base.scores[held], alt.scores[held], atol=0., rtol=0.)
    fake = table.query.copy()
    fake.iloc[1:, :5] = -1e6
    alternate = evidence(Table(table.x, table.y, fake), ids, 13, device="cpu")
    torch.testing.assert_close(base.scores[:24], alternate.scores[:24])
    np.testing.assert_allclose(base.refit[:1], alternate.refit[:1], atol=1e-9)
    np.testing.assert_allclose(base.disagreement[:1], alternate.disagreement[:1], atol=1e-9)


def test_constant_targets_and_malformed_support():
    pytest.importorskip("catboost")
    from _rars_reg_reader import evidence

    data = _example(n=32, q=6)
    table = Table(data.x, np.full(32, 37.), data.query)
    ids = np.arange(8)
    output = evidence(table, ids, 9, device="cpu")
    np.testing.assert_allclose(output.refit, 37., atol=1e-12)
    assert output.risk == pytest.approx(0., abs=1e-12)
    for illegal in (ids[:2], ids - 1, ids + 29, ids * 0, ids.astype(float)):
        with pytest.raises(ValueError):
            evidence(table, illegal, 9, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available() or not CHECKPOINT.is_file(), reason="A800 checkpoint")
def test_prediction_uses_one_icl_per_view_and_only_the_selected_rows(monkeypatch):
    pytest.importorskip("catboost")
    from _rars_reg_data import Task
    from compare_rars_regression import predict_rars, quarter

    table = _example(n=109, q=22)
    model = Frozen()
    calls = []
    head = model.model.icl_predictor
    real = head._icl_predictions_repr_cache

    def measured(h, k):
        calls.append((h.shape[1], k))
        return real(h, k)

    monkeypatch.setattr(head, "_icl_predictions_repr_cache", measured)
    seed = seed_for("synthetic", "dev", 17)
    out = predict_rars(table.x, table.y, table.query, engine=model, seed=seed)
    assert calls == [(28 + 22, 28)]
    task = Task("dev", "synthetic", "dev", 131)
    item, = quarter(model, table, task, "17", ["single"])
    _, pred = item
    assert calls == [(50, 28)] * 3
    np.testing.assert_allclose(out, pred.means["ours"], atol=1e-5)
    assert pred.bills["ours"]["reader"] > 0 and pred.bills["ours"]["write"] > 0
    for name, cost in pred.bills["subset"].items():
        assert cost == pred.bills["ours"][name]
    assert pred.bills["matched"]["extra_icl"] == sum(pred.bills["subset"][x] for x in ("icl", "decoder"))
    assert pred.bills["prior"]["reader"] < pred.bills["no_refit"]["reader"] < pred.bills["ours"]["reader"]
    from report_rars_regression import _reader_costs

    for method, bill in pred.bills.items():
        extra = _reader_costs(pred, method)
        assert extra["matmul"] == bill.get("reader", 0) + bill.get("write", 0)
        if method == "ours":
            assert extra["extra_feature_proxy"] > 0 and extra["boost_hist_proxy"] > 0
    probe = Table(table.x, table.y, table.query.iloc[:5].copy())
    changed = predict_rars(probe.x, probe.y, probe.query, engine=model, seed=seed)
    np.testing.assert_allclose(out[:5], changed, atol=2e-4, rtol=1e-5)


# ---- Serialization and equal-dataset aggregation
def test_saved_prediction_roundtrip_and_corruption(tmp_path):
    from _rars_reg_run import Prediction, read_result, write_result

    file = tmp_path / "result.npz"
    ids = np.array([1, 5, 7])
    pred = Prediction(ids, {"subset": np.arange(8.)}, {"subset": {"col": 12}}, [2], {})
    write_result(file, dict(n=16, q=8, requested=1), pred)
    meta, checked = read_result(file)
    assert meta["k"] == len(ids) and meta["views"] == 1
    np.testing.assert_array_equal(pred.ids, checked.ids)
    with pytest.raises(FileExistsError):
        write_result(file, dict(n=16, q=8, requested=1), pred)
    with np.load(file, allow_pickle=False) as data:
        wrong = dict(data)
    wrong["ids"] = ids[::-1]
    corrupt = tmp_path / "corrupt.npz"
    np.savez(corrupt, **wrong)
    with pytest.raises(ValueError, match="Corrupt"):
        read_result(corrupt)


def test_fold_then_dataset_weighting_and_four_way_ranks():
    from report_rars_regression import EXTRAS, STAGES, _aggregate, _summaries

    rows = []
    # Table 1 has twice as many folds. A diagnostic oracle must not alter the four-way ranking.
    for name, folds in (("one", 2), ("two", 1)):
        for fold in range(folds):
            for method, rmses in {"full": [1.], "subset": [2., 3., 4.], "ours": [1., 2., 3.],
                                  "localized": [2.], "reader": [0., 0., 0.]}.items():
                for i, error in enumerate(rmses):
                    f = 10. if name == "two" else 1.
                    charge = 100 if method == "full" else 40
                    row = dict(suite="test", protocol="single", name=name, split=fold, method=method, trial=i,
                               n=100, q=10, d=3, k=25, views=1, view_dim=3, requested=1, rmse=error * f,
                               mae=error * f, nrmse=error, r2=1. - error ** 2, matrix=charge, extended=charge,
                               stress=charge, deep=25, pairs=875)
                    rows.append({**row, **dict.fromkeys((*STAGES, *EXTRAS), 0)})
    data = pd.DataFrame(rows)
    tables = _aggregate(data)
    ours = tables[tables.method == "ours"]
    assert ours.rmse.mean() == pytest.approx(11.)
    assert (ours["rank"] == 2.5).all() and (ours.improvability == 50.).all()
    summary, _ = _summaries(tables)
    item = summary[(summary.method == "ours") & (summary.scope == "all")].iloc[0]
    assert item.tables == 2 and item.splits == 3 and item.total_save_pct == pytest.approx(60.)
    assert item.wins_subset == 2
    with pytest.raises(ValueError, match="Incomplete"):
        _aggregate(data.iloc[:-1])


def test_exact_zero_errors_have_defined_ratios():
    from report_rars_regression import _ratio

    values = _ratio(np.array([0., 2., 1., 0.]), np.array([0., 0., 2., 4.]))
    np.testing.assert_array_equal(values, [1., np.inf, .5, 0.])


# ---- The classification readout and its one-dimensional regression case
@pytest.mark.parametrize("width", [1, 4])
def test_residual_write_contracts_only_identifiable_scores(width):
    from tabicl._model._anchor_posterior import Pullback

    rng = torch.Generator().manual_seed(361)
    h = torch.randn(39, 16, generator=rng)
    z = torch.randn(len(h), width, generator=rng)
    if width > 1:
        z[:, -1] = 0.
        z[-5:, -1] = 1.  # A direction absent from the fitted readout.
    fit = Pullback.fit(h[:-5], z[:-5])
    gain = .5
    delta = fit.message(h, z)
    read = fit.read
    eta = .1 * read.square().sum(0).mean().clamp_min(1e-6)
    residual = z - fit.offset - (h - fit.center) @ read
    remaining = z - fit.offset - (h + gain * delta - fit.center) @ read
    # The unscaled displacement minimizes squared residual plus eta times squared norm.
    gradient = (delta @ read - residual) @ read.T + eta * delta
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=3e-6, rtol=0)
    assert torch.all(remaining.norm(dim=1) <= residual.norm(dim=1) + 1e-5)
    if width == 1:
        factor = 1. - gain * read.square().sum() / (read.square().sum() + eta)
        torch.testing.assert_close(remaining, factor * residual, rtol=2e-5, atol=2e-6)
        assert float(factor) >= 6. / 11. - 1e-7
    else:
        torch.testing.assert_close(remaining[:, -1], residual[:, -1])
