"""Account for distinct and repeated K and P rows across the full ensemble."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.base import clone

from tabicl._model._tiled_context import tiled_logits
from tabicl._model.tabicl import TabICL
from tabicl.selective import AnchorClassifier, AnchorEnsembleClassifier


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    torch.manual_seed(302)
    cfg = dict(max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
               row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2, zero_init=False)
    model = TabICL(**cfg).eval()
    ckpt = tmp_path_factory.mktemp("multi") / "weights.ckpt"
    torch.save(dict(config=cfg, state_dict=model.state_dict()), ckpt)
    x = np.random.default_rng(53).normal(size=(408, 7))
    y = np.arange(390) % 3
    return ckpt, x, y


@pytest.mark.parametrize("policy", ["independent", "shared", "cycle"])
@pytest.mark.parametrize("mode", ["conditional", "hold"])
def test_multi_view_cache_and_total_rows(data, policy, mode, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_anchor import DeepLedger

    path, x, y = data
    template = AnchorClassifier(
        path, active_rows=65, selection="sample" if policy == "cycle" else "guided",
        probe_rows=43, readout=mode, sample_seed=53, feature_groups="repeats", device="cpu",
    )
    clf = AnchorEnsembleClassifier(template, 4, policy).fit(x[:390], y)
    assert clf.support_slots_ == 4 * 65 and clf.n_contexts_ == 4
    assert len(clf.probes_) == (0 if mode == "hold" else 4 * 43)
    if policy != "independent":
        assert clf.unique_support_ == (65 if policy == "shared" else 260)
        for _, _, member in clf.members_:
            torch.testing.assert_close(member.reserved_, clf.members_[0][2].reserved_)
    trace = DeepLedger(clf.engine_.model_.icl_predictor)
    pred, cost = trace.measure(lambda: clf.predict_proba(x[390:]))
    assert cost["support"] == [4 * 65] * 2
    assert cost["calls"] == [4] * 2
    assert cost["query"] == [4 * 18 + len(clf.probes_)] * 2
    cached = clone(clf).set_params(estimator__cache="index").fit(x[:390], y)
    assert cached.cache_bytes_ > clf.cache_bytes_ > 0
    np.testing.assert_allclose(pred, cached.predict_proba(x[390:]), atol=3e-5)
    np.testing.assert_allclose(pred[[3, 0]], clf.predict_proba(x[[393, 390]]), atol=3e-5)
    assert not hasattr(template, "engine_")


def test_single_and_all_rows_agree_with_references(data):
    path, x, y = data
    template = AnchorClassifier(path, active_rows=122, selection="guided", feature_groups="axis", device="cpu")
    clf = AnchorEnsembleClassifier(template, 1).fit(x[:390], y)
    single = clone(template).fit(x[:390], y)
    np.testing.assert_allclose(clf.predict_proba(x[390:]), single.predict_proba(x[390:]), atol=1e-6)
    many = clone(clf).set_params(n_estimators=4, estimator__active_rows=1000).fit(x[:390], y)
    assert many.unique_support_ == 390 and many.support_slots_ == 1560
    engine = many.engine_
    confirm = []
    views = engine.ensemble_generator_.transform(engine.X_encoder_.transform(x[390:]), mode="both")
    for key, (xs, ys) in views.items():
        scores = tiled_logits(engine.model_, torch.Tensor(xs), torch.Tensor(ys), engine.inference_config_, 3)
        for view, order in zip(scores, engine.ensemble_generator_.class_shuffles_[key]):
            confirm.append(view[:, order])
    ref = (torch.stack(confirm).mean(0) / engine.softmax_temperature).softmax(1)
    np.testing.assert_allclose(many.predict_proba(x[390:]), ref.numpy(), atol=3e-5)


@pytest.mark.parametrize("prefix,policy", [("am", "independent"), ("acy", "cycle"), ("ash", "shared")])
def test_budget_resolution(prefix, policy, monkeypatch, data):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=data[0], seed=42)
    point = f"{prefix}_sample_repeats_4096_first/4/f25"
    model = scale._new(*scale._resolve(args, point, 20001, "amp"), 11)
    assert model.n_estimators == 4 and model.sampling == policy and model.estimator.active_rows == 5001
    full = scale._new(*scale._resolve(args, "av_first/4/0", 20001, "amp"), 11)
    assert full.n_estimators == 4 and full.estimator.active_rows > 20001

# ---- No probe slots in a view with a paired posterior
@pytest.mark.parametrize("policy", ["shared", "independent"])
def test_posterior_ensemble(data, policy, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_anchor import DeepLedger

    path, x, y = data
    template = AnchorClassifier(
        path, active_rows=60, selection="sample", probe_rows=30, feature_groups="repeats",
        readout="direct", row_memory="low", prior_shift="both", cross_read="loo", blend=.25,
        min_class_rows=2048, device="cpu",
    )
    clf = AnchorEnsembleClassifier(template, 2, policy).fit(x[:390], y)
    assert clf.n_contexts_ == 2 and clf.support_slots_ == 120 and not len(clf.probes_)
    assert 60 <= clf.unique_support_ <= (60 if policy == "shared" else 120)
    trace = DeepLedger(clf.engine_.model_.icl_predictor)
    pred, cost = trace.measure(lambda: clf.predict_proba(x[390:]))
    assert cost["support"] == [120, 120] and cost["calls"] == [2, 2]
    assert cost["query"] == [36, 36]
    prep = clf.engine_.ensemble_generator_
    inputs = prep.transform(clf.engine_.X_encoder_.transform(x[390:]), mode="test")
    ref = []
    for key, offset, member in clf.members_:
        query = member._tensor(inputs[key][0][offset])
        deep, shallow = member._forward(query)
        mixed = .75 * (deep + member.shift_) + .25 * (shallow + member.shallow_shift_)
        ref.append(mixed[:, prep.class_shuffles_[key][offset]])
    np.testing.assert_allclose(pred, torch.stack(ref).mean(0).softmax(1).numpy(), atol=1e-6)
    cached = clone(clf).set_params(estimator__cache="index").fit(x[:390], y)
    np.testing.assert_allclose(pred, cached.predict_proba(x[390:]), atol=5e-5)
