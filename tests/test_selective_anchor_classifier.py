"""Check the deployable estimator, not a shared study forward."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.base import clone

from tabicl._model.tabicl import TabICL
from tabicl.selective import AnchorClassifier, PartitionClassifier


@pytest.fixture(scope="module", params=[False, True], ids=["active", "zero"])
def tiny(tmp_path_factory, request):
    """Exercise nontrivial attention and the constant-representation boundary."""
    torch.manual_seed(12)
    config = dict(max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
                  row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
                  zero_init=request.param)
    model = TabICL(**config).eval()
    file = tmp_path_factory.mktemp("anchor") / "official.ckpt"
    torch.save(dict(config=config, state_dict=model.state_dict()), file)
    return file


@pytest.mark.parametrize("readout", ["hold", "temp", "conditional", "axis", "local"])
def test_single_active_context_matches_trace(tiny, readout, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_anchor import DeepLedger

    x = np.random.default_rng(4).normal(size=(61, 6))
    y = np.tile(["z", "a", "b"], 17)
    query = x[51:]
    model = AnchorClassifier(tiny, active_rows=19, device="cpu", readout=readout, sample_seed=7, probe_rows=10)
    estimator = clone(model).fit(x[:51], y)
    assert estimator.cache_bytes_ > 0 and estimator.unique_support_ == estimator.support_slots_ == 19
    assert list(estimator.classes_) == ["a", "b", "z"] and estimator.n_contexts_ == 1
    trace = DeepLedger(estimator.engine_.model_.icl_predictor)
    prediction, cost = trace.measure(lambda: estimator.predict_proba(query))
    extra = 0 if readout == "hold" else 10
    assert cost["calls"] == [1, 1] and cost["support"] == [19, 19]
    assert cost["query"] == [10 + extra] * 2
    np.testing.assert_allclose(estimator.predict_proba(query[[1, 8]]), prediction[[1, 8]], atol=2e-5)
    np.testing.assert_allclose(prediction.sum(1), 1., atol=1e-6)


def test_conditional_order_large_enough_and_full_fallback(tiny):
    x = np.random.default_rng(77).normal(size=(422, 6)).round(1)
    y = np.arange(410) % 3
    clf = AnchorClassifier(tiny, active_rows=100, sample_seed=17, device="cpu").fit(x[:410], y)
    assert not torch.isin(clf.ids_, clf.probes_).any() and clf.order_ is not None
    assert len(clf.probes_) == 103
    prob = clf.predict_proba(x[410:])
    np.testing.assert_allclose(prob[[0, 4]], clf.predict_proba(x[[410, 414]]), atol=2e-5)
    clf.set_params(active_rows=410).fit(x[:410], y)
    assert not len(clf.probes_) and clf.memory_ is None and clf.order_ is None
    ref = PartitionClassifier(tiny, active_rows=410, device="cpu", encoder="fp32").fit(x[:410], y)
    np.testing.assert_allclose(clf.predict_proba(x[410:]), ref.predict_proba(x[410:]), atol=2e-5)


def test_anchor_method_and_cost(monkeypatch, tiny):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    method, cfg = scale._resolve(args, "a1_impact_conditional_4096_first/1/f25", 20001, "amp")
    model = scale._new(method, cfg, 111)
    assert model.active_rows == 5001 and model.probe_rows == 4096 and model.sample_seed == 111
    assert model.use_amp and model.encoder == "first" and model.readout == "conditional"
    with pytest.raises(ValueError):
        scale._resolve(args, "a1_impact_conditional_4096_first/2/f25", 20001, "amp")

@pytest.mark.parametrize("readout", ["hold", "temp", "conditional", "axis", "local"])
@pytest.mark.parametrize("k", [101, 410])
def test_cache_prefill_once_no_probe_or_query_as_key(tiny, readout, k):
    x = np.random.default_rng(28).normal(size=(423, 6)).round(1)
    y = np.arange(410) % 3
    control = AnchorClassifier(tiny, active_rows=k, sample_seed=39, readout=readout, device="cpu")
    model = clone(control).set_params(cache=True).fit(x[:410], y)
    control.fit(x[:410], y)
    assert model.cache_bytes_ >= control.cache_bytes_ + model.kv_.storage_bytes
    assert (model.calibration_ is None) == (k == 410 or readout == "hold")
    torch.testing.assert_close(model.ids_, control.ids_)
    for entry in model.kv_.deep:
        for t in (entry.key, entry.value):
            assert t.size(-2) == k and t.untyped_storage().nbytes() == t.numel() * t.element_size()
    cached = []
    def hook(module, args, kwargs):
        cached.append((args[0].size(1), kwargs["cached_kv"].key.size(-2)))

    head = model.engine_.model_.icl_predictor
    handles = [b.register_forward_pre_hook(hook, with_kwargs=True) for b in head.tf_icl.blocks]
    try:
        prob = model.predict_proba(x[410:])
        one = model.predict_proba(x[414:415])
    finally:
        for handle in handles:
            handle.remove()
    assert cached == [(13, k)] * 2 + [(1, k)] * 2
    np.testing.assert_allclose(prob, control.predict_proba(x[410:]), atol=3e-5)
    np.testing.assert_allclose(prob[4:5], one, atol=3e-5)


def test_cache_method_matches_single_view(monkeypatch, tiny):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    for spec in ("t1_kv_first/1/0", "a1_sample_condkv_4096_first/1/f25"):
        method, cfg = scale._resolve(args, spec, 20001, "amp")
        model = scale._new(method, cfg, 19)
        assert model.cache and model.use_amp and model.readout == "conditional" and model.encoder == "first"
        assert model.active_rows == (2**62 if spec.startswith("t1") else 5001)

@pytest.mark.parametrize("group", ["axis", "joint"])
@pytest.mark.parametrize("readout", ["conditional", "hold"])
def test_guided_input_matches_cached_and_singleton(tiny, group, readout):
    from tabicl._model._anchor_policy import AnchorPlan
    x = np.random.default_rng(142).normal(size=(454, 7)).round(1)
    y = np.arange(439) % 3
    kwargs = dict(
        model_path=tiny, active_rows=108, selection="guided", feature_groups=group, readout=readout,
        sample_seed=31, device="cpu", probe_rows=95,
    )
    reference = AnchorClassifier(**kwargs).fit(x[:439], y)
    prediction = reference.predict_proba(x[439:])
    model = AnchorClassifier(cache=True, **kwargs).fit(x[:439], y)
    plan = AnchorPlan.build(model.support_, model.labels_, 3, 108, 31, 95, "guided")
    assert model.selected_by_ == plan.effective
    torch.testing.assert_close(model.ids_, plan.ids)
    mask = torch.ones(439, dtype=torch.bool)
    mask[torch.cat((plan.ids, plan.probes))] = False
    torch.testing.assert_close(model.groups_.x, model.support_[mask])
    torch.testing.assert_close(model.groups_.y, model.labels_[mask])
    assert len(model.groups_.x) == 439 - 108 - 95
    assert model.cache_bytes_ > reference.cache_bytes_
    np.testing.assert_allclose(model.predict_proba(x[439:]), prediction, atol=3e-5)
    np.testing.assert_allclose(model.predict_proba(x[441:442]), prediction[2:3], atol=3e-5)
    model.set_params(active_rows=439).fit(x[:439], y)
    assert model.selected_by_ == "full" and model.groups_ is None and model.scale_ is None


def test_input_policy_and_phase_hooks(monkeypatch, tiny):
    from contextlib import ExitStack
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale
    from profile_selective import _Timer

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    for mode, cache, readout in (("input", False, "conditional"), ("inputkv", True, "conditional"),
                                 ("inputraw", False, "hold")):
        method, cfg = scale._resolve(args, f"a1_guided_{mode}_4096_first/1/f25", 20001, "amp")
        model = scale._new(method, cfg, 19)
        assert model.cache == cache and model.readout == readout and model.feature_groups == "axis"
        assert model.selection == "guided" and model.active_rows == 5001
    with ExitStack() as stack:
        timer = _Timer()
        timer.track(stack)
        assert "selection" in timer.calls and "input_votes" in timer.calls

@pytest.mark.parametrize("group", ["none", "axis", "joint"])
@pytest.mark.parametrize("classes", [2, 3])
def test_prepared_bank_matches_unprepared_kv(tiny, group, classes):
    x = np.random.default_rng(141).normal(size=(484, 7)).round(1)
    y = np.arange(439) % classes
    model = AnchorClassifier(
        tiny, active_rows=108, selection="guided", feature_groups=group,
        sample_seed=39, device="cpu", cache=True,
    ).fit(x[:439], y)
    cached = clone(model).set_params(cache="index").fit(x[:439], y)
    assert cached.lookup_ is not None and cached.memory_ is None
    assert cached.groups_ is None and (cached.input_tables_ is None) == (group == "none")
    assert cached.cache_bytes_ >= cached.kv_.storage_bytes
    np.testing.assert_allclose(cached.predict_proba(x[439:]), model.predict_proba(x[439:]), atol=3e-5)
    np.testing.assert_allclose(cached.predict_proba(x[442:443]), model.predict_proba(x[442:443]), atol=3e-5)
    with pytest.raises(ValueError, match="includes calibration"):
        cached._evidence(cached.support_, None, True)

@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("readout", ["hold", "conditional"])
def test_omitted_repeat_inputs_identical_for_compiled_and_cold(tiny, classes, readout):
    from tabicl._model._anchor_groups import RankGroups
    from tabicl._model._anchor_order import reserve
    from tabicl._model._anchor_equality import equality_group
    from tabicl._model._anchor_frequency import input_group

    gen = np.random.default_rng(17)
    x = gen.normal(size=(32, 7))[gen.integers(32, size=445)]
    y = gen.integers(classes, size=411)
    model = AnchorClassifier(
        tiny, active_rows=100, selection="guided", feature_groups="repeats", probe_rows=91,
        sample_seed=31, device="cpu", cache=False, readout=readout,
    ).fit(x[:411], y)
    assert model.repeats_ is not None
    assert model.repeats_.x is model.groups_.x
    probes = reserve(len(y), 100, 31, 91, model.support_.device)
    source = RankGroups.fit(model.support_, model.labels_, classes, model.ids_, probes, 31)
    torch.testing.assert_close(model.repeats_.x, source.x)
    target = torch.cat((model.support_[model.ids_], model.support_[probes], model._query(x[411:])))
    width = model.engine_.model_.col_embedder.feature_group_size
    raw = (source.x[:, None, :] == target[None, :, :]).all(2)
    counts = raw.T.float() @ torch.nn.functional.one_hot(source.y.long(), classes).float()
    expected = torch.cat((source.retrieve(target, 100, width, "axis"),
                          input_group(equality_group(counts), 100, width)), dim=2)
    torch.testing.assert_close(model._extra(target), expected)
    prediction = model.predict_proba(x[411:])
    for cache in (True, "index"):
        other = clone(model).set_params(cache=cache).fit(x[:411], y)
        assert other.repeats_ is not None
        assert other.cache_bytes_ > other.kv_.storage_bytes + other.repeats_.prefix.numel() * 4
        np.testing.assert_allclose(other.predict_proba(x[411:]), prediction, atol=3e-5)
        np.testing.assert_allclose(other.predict_proba(x[419:420]), prediction[8:9], atol=3e-5)
    unique = gen.normal(size=(411, 7))
    model.fit(unique, y)
    assert model.repeats_ is None
    ref = clone(model).set_params(feature_groups="axis").fit(unique, y)
    np.testing.assert_allclose(ref.predict_proba(x[411:]), model.predict_proba(x[411:]), atol=3e-5)

@pytest.mark.parametrize("representation", ["linear", "ranks", "normal", "hybrid", "indicator", "mixed"])
def test_full_metric_has_same_class_floor_and_cache_results(tiny, representation):
    from tabicl._model._anchor_floor import class_floor
    from tabicl._model._anchor_policy import AnchorPlan

    x = np.random.default_rng(34).normal(size=(500, 6))
    x[:, 0] = np.round(x[:, 0], 0)
    y = np.concatenate([np.zeros(291), np.ones(173), np.full(23, 2)])
    base = AnchorClassifier(tiny, active_rows=109, selection="guided", feature_groups="repeats",
                            probe_rows=81, device="cpu", min_class_rows=2048, representation=representation)
    ref = clone(base).fit(x[:487], y)
    plan = AnchorPlan.build(ref.support_, ref.labels_, 3, 109, 0, 81, "guided")
    torch.testing.assert_close(ref.ids_, class_floor(ref.labels_, plan.ids, plan.probes, 3, 0, 2048))
    assert not torch.isin(ref.ids_, plan.probes).any()
    assert len(ref.ids_) == 109
    counts = torch.bincount(ref.labels_[ref.ids_].long())
    eligible = torch.bincount(ref.labels_.long()) - torch.bincount(ref.labels_[plan.probes].long(), minlength=3)
    assert (counts >= eligible.clamp_max(36)).all()
    q = x[487:]
    prob = ref.predict_proba(q)
    for cache in (True, "index"):
        est = clone(base).set_params(cache=cache).fit(x[:487], y)
        torch.testing.assert_close(est.ids_, ref.ids_)
        np.testing.assert_allclose(prob, est.predict_proba(q), atol=4e-5)
        np.testing.assert_allclose(prob[:1], est.predict_proba(q[:1]), atol=4e-5)
        if representation == "hybrid" and cache == "index":
            assert est.lookup_.weights.shape == (487, 12)
            assert est.lookup_.mapping.ordered.size(1) == 487 - 81
            assert est.cache_bytes_ >= est.kv_.storage_bytes + (487 - 81 + 487 * 2) * 6 * 4


def test_floor_benchmark_point_and_cycle_validation(monkeypatch, tiny):
    from tabicl.selective import AnchorEnsembleClassifier
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    method, cfg = scale._resolve(args, "a1_guided_hybrididx_4096_first/1/f25", 20001, "amp")
    model = scale._new(method, cfg, 111)
    assert model.active_rows == 5001 and model.representation == "hybrid"
    assert model.min_class_rows == 2048 and model.cache == "index" and model.feature_groups == "repeats"
    x = np.random.default_rng(3).normal(size=(210, 5))
    y = np.arange(len(x)) % 2
    base = AnchorClassifier(tiny, selection="sample", active_rows=40, min_class_rows=2)
    with pytest.raises(ValueError):
        AnchorEnsembleClassifier(base, 2, "cycle").fit(x, y)
    for bad in (dict(min_class_rows=-1), dict(representation="bad")):
        with pytest.raises(ValueError):
            clone(base).set_params(**bad).fit(x, y)

def test_common_resident_model_preserves_table_independence(monkeypatch, tiny):
    from tabicl import TabICLClassifier
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    _, cfg = scale._resolve(args, "a1_guided_hybrid_4096_first/1/bp1250", 401, "amp")
    assert cfg.k == 51
    rng = np.random.default_rng(433)
    x = rng.standard_normal((239, 4))
    y = rng.integers(0, 3, size=224)
    subset = AnchorClassifier(tiny, 80, "guided", min_class_rows=32, representation="hybrid", device="cpu")
    base = TabICLClassifier(model_path=tiny, n_estimators=1, device="cpu", use_amp=False, allow_auto_download=False)
    cases = [base, subset, clone(base).set_params(kv_cache="kv"), clone(subset).set_params(cache="index")]
    ref = [clone(t).fit(x[:224], y).predict_proba(x[224:]) for t in cases]
    original = TabICLClassifier._load_model
    with scale._resident(True, tiny, "cpu"):
        trained = []
        for case, expected in zip(cases, ref):
            est = clone(case).fit(x[:224], y)
            engine = getattr(est, "engine_", est)
            trained.append(engine)
            np.testing.assert_allclose(est.predict_proba(x[224:]), expected, atol=3e-5)
        assert len({id(t.model_) for t in trained}) == 1
        assert len({id(t.ensemble_generator_) for t in trained}) == len(cases)
        with pytest.raises(ValueError):
            clone(base).set_params(model_path=tiny.with_name("missing.ckpt")).fit(x[:224], y)
    assert TabICLClassifier._load_model is original
    with scale._resident(False, tiny, "cpu"):
        assert TabICLClassifier._load_model is original

@pytest.mark.parametrize("preprocessing", ["codes", "device"])
@pytest.mark.parametrize("cache", [False, "index"])
@pytest.mark.parametrize("k", [83, 507])
def test_device_estimator_uses_training_only_categories_and_statistics(tiny, preprocessing, cache, k):
    import pandas as pd
    from tabicl.selective import AnchorEnsembleClassifier

    rng = np.random.default_rng(2031)
    x = pd.DataFrame(rng.uniform(-3, 3, size=(516, 4)), columns=list("abcd"))
    x["c"] = np.nan
    x.loc[17:36, "b"] = np.nan
    codes = rng.choice(["foo", "bar", None], size=len(x))
    codes[-1] = "new"
    x["e"] = pd.Categorical(codes, categories=["new", "foo", "bar"])
    x["f"] = x.a < 1.
    y = rng.choice(["z", "a", "s"], size=507)
    q = x[507:].copy()
    q["e"] = q.e.cat.reorder_categories(["bar", "foo", "new"])
    base = AnchorClassifier(tiny, k, "guided", sample_seed=7, device="cpu", feature_groups="repeats",
                            min_class_rows=5, representation="hybrid", cache=cache)
    fast = clone(base).set_params(preprocessing=preprocessing)
    a, b = base.fit(x[:507], y), fast.fit(x[:507], y)
    assert list(a.classes_) == list(b.classes_) == ["a", "s", "z"]
    assert b.engine_.ensemble_generator_.supports.data_ptr() == b.support_.data_ptr()
    assert b.cache_bytes_ > a.cache_bytes_
    torch.testing.assert_close(a.support_, b.support_)
    torch.testing.assert_close(a.ids_, b.ids_)
    torch.testing.assert_close(a.probes_, b.probes_)
    torch.testing.assert_close(a._query(q), b._query(q))
    expected = a.predict_proba(q)
    np.testing.assert_allclose(b.predict_proba(q), expected, atol=3e-5)
    np.testing.assert_allclose(b.predict_proba(q.iloc[[-1]]), expected[[-1]], atol=3e-5)
    with pytest.raises(ValueError):
        AnchorEnsembleClassifier(fast, 2).fit(x[:507], y)


@pytest.mark.parametrize("mode", ["codes", "device"])
def test_device_benchmark_and_latency_controls(tiny, mode, monkeypatch):
    import pandas as pd
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale
    from match_selective_scale import _control_set

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    methods = [f"t1_{mode}kv_first/1/0", f"t1_{mode}_first/1/0", f"t1_{mode}sample_first/1/f25",
               f"t1_{mode}impact_first/1/f25", f"a1_guided_{mode}idx_4096_first/1/f25"]
    rng = np.random.default_rng(37)
    x, y = rng.normal(size=(453, 7)), rng.integers(0, 3, 447)
    for i, point in enumerate(methods):
        method, cfg = scale._resolve(args, point, 447, "amp")
        model = scale._new(method, cfg, 7)
        assert model.preprocessing == mode and bool(model.cache) == (i in (0, 4))
        model.set_params(model_path=tiny, device="cpu", use_amp=False, encoder="fp32")
        model.fit(x[:447], y)
        assert model.support_slots_ == (447 if i < 2 else 112)
        assert (len(model.probes_) > 0) == (i == 4)
        if i in (2, 3):
            ref, flags = scale._resolve(args, point.replace(mode, "").replace("_first/", "_fp32/"), 447, "fp32")
            reference = scale._new(ref, flags, 7).set_params(model_path=tiny, device="cpu").fit(x[:447], y)
            torch.testing.assert_close(model.support_[model.ids_], reference.support_)
            np.testing.assert_allclose(model.predict_proba(x[447:]), reference.predict_proba(x[447:]), atol=2e-5)
    mixed = methods + ["t1_dense_first/1/0", "t1_sample_first/1/f25"]
    frame = pd.DataFrame({"method": [s.split("/")[0] for s in mixed], "point": mixed})
    assert set(_control_set(frame, "first", "sample", mode).point) == set(methods[1:3])
    assert set(_control_set(frame, "first", "impact", mode).point) == {methods[1], methods[3]}

@pytest.mark.parametrize("mode", ["unique", "expand"])
@pytest.mark.parametrize("budget,replay", [("none", False), ("low", True), ("deep", False)])
def test_unique_and_mass_query_prediction_matches_cache(tiny, mode, budget, replay):
    rng = np.random.default_rng(441)
    x = rng.uniform(-2, 2, (133, 6))[rng.integers(133, size=580)]
    y = rng.integers(0, 3, 560)
    base = AnchorClassifier(
        tiny, 126, "guided", readout=mode, probe_rows=77, device="cpu", sample_seed=36,
        feature_groups="repeats", min_class_rows=30, preprocessing="codes", representation="hybrid",
        leaf_memory=budget, leaf_replay=replay, leaf_graph=replay,
    )
    first = clone(base).fit(x[:560], y)
    assert len(first.probe_lookup_.book.x) == 560 - 77
    assert len(first.lookup_.weights) == len(first.support_.unique(dim=0))
    assert first.cache_bytes_ > first.support_.numel() * 4
    scores = first.predict_proba(x[560:])
    for cache in (True, "index"):
        other = clone(base).set_params(cache=cache).fit(x[:560], y)
        assert other.probe_lookup_ is None and other.lookup_ is not None
        assert other.cache_bytes_ > other.kv_.storage_bytes
        names = other.calibration_.names
        assert ("tree0" in names) == (budget != "none")
        assert ("gap0" in names) == replay
        np.testing.assert_allclose(other.predict_proba(x[560:]), scores, atol=5e-5)
        np.testing.assert_allclose(other.predict_proba(x[563:564]), scores[3:4], atol=5e-5)
    first.set_params(active_rows=560).fit(x[:560], y)
    assert first.leaves_ is None and first.probe_lookup_ is None and first.lookup_ is None


def test_probe_labels_cannot_enter_spatial_memory_before_calibration(tiny):
    rng = np.random.default_rng(398)
    x = rng.normal(size=(370, 7)).round(1)
    y = rng.integers(0, 2, size=len(x))
    base = AnchorClassifier(
        tiny, 69, "guided", readout="unique", probe_rows=80, device="cpu", sample_seed=17,
        leaf_memory="low", leaf_replay=True, feature_groups="repeats", representation="hybrid",
    )
    true = clone(base).fit(x, y)
    mixed = y.copy()
    mixed[true.probes_.numpy()] = 1 - mixed[true.probes_.numpy()]
    alt = clone(base).fit(x, mixed)
    torch.testing.assert_close(true.ids_, alt.ids_)
    probe_x = true.support_[true.probes_]
    logits = torch.randn(80, 2)
    a = true._evidence(probe_x, logits, True)
    b = alt._evidence(probe_x, logits, True)
    torch.testing.assert_close(a, b)
    assert not torch.equal(true._evidence(probe_x, logits, False)["exact1"],
                           alt._evidence(probe_x, logits, False)["exact1"])
    assert not torch.equal(true._calibrate(logits).weights, alt._calibrate(logits).weights)


def test_leaf_recipes_and_invalid_settings(monkeypatch, tiny):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    for name, budget, gap in (("codesalign", "deep", True), ("codestree", "deep", False),
                              ("codeswide", "wide", True), ("codesdistinct", "none", False)):
        method, cfg = scale._resolve(args, f"a1_guided_{name}idx_4096_first/1/f25", 25431, "amp")
        model = scale._new(method, cfg, 44)
        assert model.preprocessing == "codes" and model.readout == "unique" and model.cache == "index"
        assert model.leaf_memory == budget and model.leaf_replay == gap
        assert model.leaf_graph == (budget != "none")
        assert model.min_class_rows == 2048 and model.representation == "hybrid"
    x = np.ones((11, 2))
    y = np.arange(11) % 2
    for settings in (dict(leaf_memory="missing"), dict(leaf_graph=True), dict(leaf_replay=True),
                     dict(leaf_memory="deep"), dict(leaf_replay=1)):
        with pytest.raises(ValueError):
            AnchorClassifier(tiny, **settings).fit(x, y)


@pytest.mark.parametrize("readout", ["direct", "posterior", "unique"])
@pytest.mark.parametrize("memory", ["local", "low"])
def test_posterior_writes_in_joint_and_prefill(monkeypatch, tiny, readout, memory):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_anchor import DeepLedger

    rng = np.random.default_rng(719)
    x = rng.normal(size=(641, 8))
    y = rng.integers(0, 3, size=600)
    base = AnchorClassifier(
        tiny, 150, "guided", readout, 80, metric_steps=3, device="cpu", sample_seed=19, row_memory=memory,
        feature_groups="repeats", representation="hybrid", use_amp=False,
    )
    first = clone(base).fit(x[:600], y)
    assert len(first.reserved_) == 80
    p = 0 if readout == "direct" else 80
    assert len(first.probes_) == p and first.projection_ is None
    prior = first.posterior_
    assert len(prior.fit_ids) + len(prior.validation_ids) == 600 - 150 - p
    ledger = DeepLedger(first.engine_.model_.icl_predictor)
    prob, counts = ledger.measure(lambda: first.predict_proba(x[600:]))
    assert counts["support"] == [150] * 2
    assert counts["query"] == [41 + p] * 2
    assert np.allclose(prob.sum(1), 1.) and first.projection_ is None
    refit = clone(base).set_params(cache="index").fit(x[:600], y)
    assert refit.projection_ is not None
    assert refit.cache_bytes_ > refit.kv_.storage_bytes
    torch.testing.assert_close(refit.ids_, first.ids_)
    np.testing.assert_allclose(prob, refit.predict_proba(x[600:]), rtol=2e-4, atol=3e-5)
    np.testing.assert_allclose(prob[7:8], refit.predict_proba(x[607:608]), rtol=2e-4, atol=3e-5)
    refit.set_params(active_rows=650).fit(x[:600], y)
    assert refit.posterior_ is None and refit.projection_ is None
    assert np.isfinite(refit.predict_proba(x[600:])).all()


def test_posterior_two_parameter_readout_excludes_probes(tiny):
    rng = np.random.default_rng(27)
    x = rng.normal(size=(650, 6))
    y = rng.integers(0, 3, size=600)
    base = AnchorClassifier(tiny, 121, "guided", "posterior", 75, device="cpu", cache=True,
                            row_memory="local", use_amp=False)
    first = clone(base).fit(x[:600], y)
    perm = y.copy()
    idx = first.probes_.numpy()
    perm[idx] = (y[idx] + 1) % 3
    second = clone(base).fit(x[:600], perm)
    assert first.calibration_.names == ("deep", "posterior")
    assert not torch.equal(first.calibration_.weights, second.calibration_.weights)
    torch.testing.assert_close(first.posterior_.reader.weights, second.posterior_.reader.weights)
    torch.testing.assert_close(first.projection_.read, second.projection_.read)
    with torch.no_grad():
        torch.testing.assert_close(first._deep(first._query(x[600:])), second._deep(second._query(x[600:])))
    for params in (dict(row_memory="none"), dict(row_gain=float("inf")), dict(row_memory="other")):
        with pytest.raises(ValueError):
            clone(base).set_params(**params).fit(x[:600], y)
    with pytest.raises(ValueError, match="256"):
        clone(base).fit(x[:200], y[:200])


def test_posterior_recipe_options(monkeypatch, tiny):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    for spec, readout, floor, gain in (
        ("project", "direct", 0, .5), ("projectfloor", "direct", 2048, .5),
        ("posterior", "posterior", 0, .5), ("prior", "posterior", 0, 0.), ("dualmemory", "unique", 2048, .5),
    ):
        method, cfg = scale._resolve(args, f"a1_guided_codes{spec}idx_4096_first/1/f25", 31287, "amp")
        model = scale._new(method, cfg, 17)
        assert model.readout == readout and model.row_gain == gain
        assert model.min_class_rows == floor and model.row_memory == "wide" and model.cache == "index"


@pytest.mark.parametrize("gain, blend", [(.5, .25), (0., .25), (.5, 0.)])
@pytest.mark.parametrize("address", [True, "loo", "fold", "paired"])
def test_cross_read_one_context_cache_and_shift(monkeypatch, tiny, gain, blend, address):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_anchor import DeepLedger

    rng = np.random.default_rng(115)
    x = rng.normal(size=(640, 7))
    y = rng.choice(3, p=[.65, .23, .12], size=600)
    recipe = AnchorClassifier(
        tiny, 149, "guided", "direct", 80, metric_steps=3, device="cpu", sample_seed=19, row_memory="local",
        feature_groups="repeats", min_class_rows=80, representation="hybrid", use_amp=False,
        cross_read=address, prior_shift="both" if blend and address == "loo" else True, blend=blend, row_gain=gain,
    )
    joint = clone(recipe).fit(x[:600], y)
    cached = clone(recipe).set_params(cache="index").fit(x[:600], y)
    assert not len(cached.probes_) and cached.cache_bytes_ > cached.kv_.storage_bytes
    assert (getattr(joint.posterior_, "companion", None) is not None) == (address is True)
    assert (getattr(joint.posterior_, "exclusion", None) is not None) == (address == "loo")
    ledger = DeepLedger(joint.engine_.model_.icl_predictor)
    prob, counts = ledger.measure(lambda: joint.predict_proba(x[600:]))
    assert counts["support"] == [149] * 2 and counts["query"] == [40] * 2
    np.testing.assert_allclose(cached.predict_proba(x[600:]), prob, rtol=2e-4, atol=4e-5)
    np.testing.assert_allclose(cached.predict_proba(x[[611, 606]]), prob[[11, 6]], rtol=2e-4, atol=4e-5)
    with torch.no_grad():
        query = cached._query(x[600:])
        deep, shallow = cached._forward(query)
        total = torch.bincount(joint.labels_.long(), minlength=3)
        kept = torch.bincount(joint.labels_[joint.ids_].long(), minlength=3)
        adjust = ((total + 1.) / (total - kept + 1.)).log() if recipe.prior_shift == "both" else 0.
        expected = (1. - blend) * (deep + ((total + 1.) / (kept + 1.)).log()) + blend * (shallow + adjust)
        torch.testing.assert_close(cached._correct(query, deep, shallow).softmax(1), expected.softmax(1))
    cached.set_params(active_rows=600).fit(x[:600], y)
    assert cached.shift_ is None and cached.posterior_ is None and cached.shallow_shift_ is None
    assert np.isfinite(cached.predict_proba(x[600:])).all()
    for config in (dict(row_memory="none"), dict(blend=1.1), dict(readout="posterior"), dict(cross_read=1)):
        with pytest.raises(ValueError):
            clone(recipe).set_params(**config).fit(x[:600], y)


def test_cross_read_recipe(monkeypatch, tiny):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    for mode, gain, factor, shift in (
        ("cross", .5, 0., False), ("crossshift", .5, 0., True), ("crossblend", .5, .25, True),
        ("crossbase", 0., .25, True), ("mix", .5, .25, True),
    ):
        method, cfg = scale._resolve(args, f"a1_guided_codes{mode}idx_4096_first/1/f25", 31287, "amp")
        model = scale._new(method, cfg, 17)
        assert model.readout == "direct" and model.row_gain == gain
        assert model.cross_read == (mode != "mix") and model.blend == factor and model.prior_shift == shift
        assert model.min_class_rows == 2048 and model.row_memory == "wide" and model.cache == "index"


def test_direct_row_models_account_for_all_deep_rows(monkeypatch, tiny):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_real as real
    import benchmark_selective_scale as scale
    import summarize_selective_scale as summary

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    for mode, (_, gain, readout, floor, _) in real.ROW_MODES.items():
        assert (mode in summary.DIRECT) == (readout == "direct")
        method, cfg = scale._resolve(args, f"a1_guided_{mode}_4096_first/1/f25", 31287, "amp")
        model = scale._new(method, cfg, 17)
        assert model.readout == readout and model.row_gain == gain and model.min_class_rows == floor
        assert (model.cross_read == "loo") == mode.removeprefix("codes").startswith("loo")
        assert (model.cross_read == "fold") == mode.removeprefix("codes").startswith("fold")
        assert (model.cross_read == "paired") == mode.removeprefix("codes").startswith("paired")
        assert model.fused_histogram == mode.removeprefix("codes").startswith(("loofused", "foldfused", "pairedfused"))
        assert (model.prior_shift == "both") == (mode in real.BOTH_PRIORS)


@pytest.mark.parametrize("name,mode", [("both", "looboth"), ("fold", "fold"), ("fold", "paired")])
def test_full_matched_readout(monkeypatch, tiny, name, mode):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale
    from study_selective_anchor import DeepLedger

    args = Namespace(target=8192, ckpt=tiny, seed=42)
    x = np.random.default_rng(195).normal(size=(591, 9))
    y = np.arange(573) % 3
    n = len(y)

    def recipe(point):
        model = scale._new(*scale._resolve(args, point, n, "fp32"), 17)
        return model.set_params(model_path=tiny, device="cpu", preprocessing="official").fit(x[:n], y)

    full = recipe(f"t1_codes{name}_fp32/1/0")
    student = recipe(f"a1_sample_codes{mode}_4096_fp32/1/f25")
    raw = recipe("t1_codes_fp32/1/0")
    assert torch.equal(full.partition_, student.ids_) and torch.equal(full.ids_, raw.ids_)
    assert full.support_slots_ == full.unique_support_ == n and len(full.probes_) == 0
    query = full._query(x[n:])
    trace = DeepLedger(full.engine_.model_.icl_predictor)
    pred, cost = trace.measure(lambda: full.predict_proba(x[n:]))
    assert cost["support"] == [n, n] and cost["query"] == [len(query)] * 2
    with torch.no_grad():
        original = raw._deep(query)
        _, scores = student._forward(query)
        adjust = student.shallow_shift_ if name == "both" else 0.
        logits = .75 * original + .25 * (scores + adjust)
        order = next(iter(full.engine_.ensemble_generator_.class_shuffles_.values()))[0]
        np.testing.assert_allclose(pred, logits.softmax(1).numpy()[:, order], atol=1e-5)
    assert full.cache_bytes_ > raw.cache_bytes_ and full.shift_ is None


@pytest.mark.parametrize("reader", ["loo", "fold", "paired"])
def test_direct_write_contributes_to_deep_logits(tiny, reader):
    rng = np.random.default_rng(2008)
    x = rng.normal(size=(640, 7))
    y = (x[:600, 0] + x[:600, 1] > 0.).astype(int)
    model = AnchorClassifier(
        tiny, 149, "sample", "direct", 40, metric_steps=3, device="cpu", sample_seed=18, row_memory="local",
        feature_groups="repeats", min_class_rows=21, use_amp=False, cross_read=reader, row_gain=.5,
    ).fit(x[:600], y)
    original = model.predict_proba(x[600:])
    model.set_params(row_gain=0.)
    disabled = model.predict_proba(x[600:])
    if model.engine_.model_.zero_init:
        np.testing.assert_allclose(disabled, original, atol=1.e-5)
    else:
        assert np.max(np.abs(disabled - original)) > 1.e-5


@pytest.mark.parametrize("mode,cache", [("amp", False), ("amp", "index"), ("fp32", False)])
def test_budget_constructor_matches_registered_point(monkeypatch, mode, cache):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=scale.OFFICIAL, seed=42)
    n = 34123
    encoder = "first" if mode == "amp" else "fp32"
    point = f"a1_sample_codespaired{'idx' if cache else ''}_4096_{encoder}/1/f25"
    expected = scale._new(*scale._resolve(args, point, n, mode), 811)
    estimator = AnchorClassifier.from_budget(
        scale.OFFICIAL, (n + 3) // 4, device="cuda:0", use_amp=mode == "amp", sample_seed=811, cache=cache,
    )
    assert clone(estimator).get_params() == expected.get_params()


@pytest.mark.parametrize("variant,rule", [
    ("fixed", "dual"), ("output_only", "off"), ("resolution", "resolution"),
])
def test_budget_variants_match_measurement_and_prefill(tiny, variant, rule, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_calibrated import CalibratedAnchor
    from study_selective_anchor import DeepLedger

    x = np.random.default_rng(9001).normal(size=(528, 5))
    y = (x[:512, 1] * x[:512, 3] > 0.).astype(int)
    ref = CalibratedAnchor(tiny, 129, sample_seed=37, device="cpu", use_amp=False, rule=rule)
    ref.fit(x[:512], y)
    predicted = ref.predict_proba(x[512:])
    model = AnchorClassifier.from_budget(tiny, 129, sample_seed=37, device="cpu", use_amp=False, variant=variant)
    direct = clone(model).fit(x[:512], y)
    assert direct.n_contexts_ == 1 and direct.support_slots_ == 129 and not len(direct.probes_)
    torch.testing.assert_close(direct.ids_, ref.ids_)
    trace = DeepLedger(direct.engine_.model_.icl_predictor)
    result, ledger = trace.measure(lambda: direct.predict_proba(x[512:]))
    assert ledger["calls"] == [1, 1] and ledger["support"] == [129, 129] and ledger["query"] == [16, 16]
    np.testing.assert_allclose(result, predicted, atol=1.e-6)
    cached = clone(model).set_params(cache="index").fit(x[:512], y)
    assert cached.cache_bytes_ > 0 and (cached.query_gain_ is not None) == (variant == "resolution")
    np.testing.assert_allclose(cached.predict_proba(x[512:]), predicted, atol=2.e-5)
    np.testing.assert_allclose(cached.predict_proba(x[[517, 519]]), predicted[[5, 7]], atol=2.e-5)
    # A refit with all rows active must not keep the previous posterior or gain.
    cached.fit(x[:81], y[:81])
    assert cached.posterior_ is None and cached.query_gain_ is None
    assert cached.support_slots_ == 81 and np.isfinite(cached.predict_proba(x[512:])).all()


def test_resolution_strength_and_settings():
    from tabicl._model._anchor_posterior import ResolutionMessage, _resolution_gain

    for scores, expected in [(torch.ones(3, 4), 0.), (torch.eye(3) * 200., 1.)]:
        assert float(_resolution_gain(scores)) == pytest.approx(expected)
    with pytest.raises(ValueError):
        AnchorClassifier.from_budget("missing", 88, variant="auto")
    with pytest.raises(ValueError):
        AnchorClassifier("missing", row_weighting="resolution").fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        ResolutionMessage(torch.zeros(2, 3), 0, .5)(torch.randn(1, 2, 5))


@pytest.mark.parametrize("variant", [
    "pair_variance", "pair_resolution", "pair_output_only", "variance",
    "union_resolution", "union_variance", "union_output_only",
])
def test_budget_exact_dictionary_matches_research_and_cache(tiny, variant, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_calibrated import CalibratedAnchor
    from _selective_compact_reader import CompactReader
    from _selective_interaction_reader import InteractionReader
    from study_selective_anchor import DeepLedger

    rng = np.random.default_rng(3100)
    data = rng.integers(0, 7, (559, 6)).astype(np.float32)
    data[::8] = data[3]
    x, q = data[:540], data[540:]
    y = (x[:, 0] + x[:, 2]).astype(int) % 3
    options = dict(sample_seed=411, device="cpu", use_amp=False)
    if variant == "variance":
        ref = CompactReader(tiny, 135, kind="bare", **options)
    elif variant.endswith("_resolution"):
        ref = CalibratedAnchor(tiny, 135, keys=True, rule="resolution", moments=variant.startswith("union"), **options)
    else:
        mode = "late" if variant.endswith("only") else "variance"
        ref = InteractionReader(tiny, 135, treatment=mode, kind=variant.split("_")[0], **options)
    ref.fit(x, y)
    expected = ref.predict_proba(q)
    estimator = AnchorClassifier.from_budget(tiny, 135, variant=variant, **options)
    direct = clone(estimator).fit(x, y)
    assert direct.n_contexts_ == 1 and not len(direct.probes_) and direct.groups_ is None
    assert direct.exact_pairs == (variant != "variance")
    assert direct.class_moments == variant.startswith("union_")
    assert (direct.posterior_.dictionary is not None) == direct.exact_pairs
    torch.testing.assert_close(ref.ids_, direct.ids_)
    torch.testing.assert_close(ref.posterior_.active, direct.posterior_.active)
    trace = DeepLedger(direct.engine_.model_.icl_predictor)
    actual, visits = trace.measure(lambda: direct.predict_proba(q))
    assert visits["support"] == [135, 135] and visits["query"] == [len(q), len(q)]
    np.testing.assert_allclose(actual, expected, atol=1.e-6)
    cached = clone(estimator).set_params(cache="index").fit(x, y)
    assert cached.cache_bytes_ > 0 and cached.support_slots_ == 135
    assert (cached.query_gain_ is None) == variant.endswith("only")
    np.testing.assert_allclose(cached.predict_proba(q[[7, 2]]), expected[[7, 2]], atol=2.e-5)
    np.testing.assert_allclose(cached.predict_proba(q), expected, atol=2.e-5)
    cached.fit(x[:90], y[:90])
    assert cached.support_slots_ == 90 and cached.posterior_ is None and cached.query_gain_ is None


def test_exact_key_options_require_the_calibrated_fold_recipe():
    with pytest.raises(ValueError):
        AnchorClassifier("missing", class_moments=True).fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        AnchorClassifier("missing", exact_pairs=True).fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError):
        AnchorClassifier("missing", row_weighting="variance").fit([[0], [1]], [0, 1])
