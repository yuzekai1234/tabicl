"""Estimator contracts including feature normalization, class shuffles and independent queries."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from tabicl import TabICLClassifier
from tabicl._model._reader import ResidualReader
from tabicl._model.tabicl import TabICL
from tabicl.selective import PartitionClassifier, SelectiveClassifier


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    """A local test-only snapshot independent of the official model."""
    torch.manual_seed(337)
    cfg = dict(
        max_classes=5, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
        row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    )
    model = TabICL(**cfg)
    reader = ResidualReader(32, (0, 1), 2, 8)
    for layer in [*reader.route.values(), *reader.output.values()]:
        torch.nn.init.normal_(layer.weight, std=0.1)
    ckpt = tmp_path_factory.mktemp("selective") / "tiny.ckpt"
    torch.save(dict(config=cfg, state_dict=model.state_dict(),
                    reader=dict(config=reader.config, state_dict=reader.state_dict()),
                    selective=dict(mode="reader_delta")), ckpt)
    return ckpt


@pytest.fixture
def table():
    """Mix column types and use non-integer labels."""
    g = np.random.default_rng(9)
    x = pd.DataFrame({
        "a": g.normal(size=61), "b": g.choice(["red", "blue", "black"], size=61),
        "c": g.normal(size=61), "d": g.random(61),
    })
    x.loc[[1, 56], "d"] = np.nan
    y = np.tile(["z", "a", "b"], 17)
    return x.iloc[:51], y, x.iloc[51:]


@pytest.mark.parametrize("sampling", ["stratified", "cells", "coverage", "conflict", "cycle"])
@pytest.mark.parametrize("pool", [True, False])
def test_cached_predictions(tiny_checkpoint, table, sampling, pool):
    """Both inference paths must unshuffle the same classes and handle unseen query subsets."""
    x, y, test = table
    estimator = SelectiveClassifier(
        tiny_checkpoint, active_rows=19, sampling=sampling, n_estimators=4, device="cpu", sample_seed=121, pool=pool,
    )
    cached = clone(estimator).set_params(cache=True).fit(x, y)
    estimator.fit(x, y)
    assert estimator.cache_bytes_ == 0 < cached.cache_bytes_
    assert list(cached.classes_) == ["a", "b", "z"]
    expected = estimator.predict_proba(test)
    np.testing.assert_allclose(cached.predict_proba(test), expected, atol=2e-5)
    np.testing.assert_allclose(cached.predict_proba(test.iloc[[4]]), expected[[4]], atol=2e-5)
    np.testing.assert_allclose(expected.sum(-1), 1., atol=1e-6)
    np.testing.assert_array_equal(cached.predict(test), cached.classes_[expected.argmax(-1)])


@pytest.mark.parametrize("cache", [False, True])
def test_full_coverage_delegates(tiny_checkpoint, table, cache):
    """Support counts within the active budget should use the original estimator."""
    x, y, test = table
    actual = SelectiveClassifier(
        tiny_checkpoint, active_rows=51, cache=cache, device="cpu", sampling="cycle", pool=True
    ).fit(x, y)
    expected = TabICLClassifier(
        model_path=tiny_checkpoint, allow_auto_download=False, kv_cache=cache, device="cpu",
        use_amp=False, use_fa3=False, n_estimators=2,
    ).fit(x, y)
    np.testing.assert_allclose(actual.predict_proba(test), expected.predict_proba(test), atol=1e-6)
    assert (actual.cache_bytes_ > 0) == cache


@pytest.mark.parametrize("k,sampling", [(1, "stratified"), (17, "cycle")])
@pytest.mark.parametrize("pool", [False, True])
def test_compact_cache_without_reader_checkpoint(tiny_checkpoint, table, tmp_path, k, sampling, pool):
    """A standard dense checkpoint must suffice for the feature-only control."""
    data = torch.load(tiny_checkpoint, map_location="cpu", weights_only=True)
    data.pop("reader")
    data.pop("selective")
    base = tmp_path / "dense.ckpt"
    torch.save(data, base)
    x, y, test = table
    cold = SelectiveClassifier(
        base, active_rows=k, memory="features", cache=False, sampling=sampling, pool=pool,
        n_estimators=4, device="cpu",
    ).fit(x, y)
    warm = clone(cold).set_params(cache=True).fit(x, y)
    for group in warm.caches_.values():
        for state in group:
            assert state.active.train_shape[1] == k
            assert state.active.num_classes == 3
            if pool:
                assert len(state.votes.labels) == len(y)
    assert cold.cache_bytes_ == 0 < warm.cache_bytes_
    expected = cold.predict_proba(test)
    assert expected.shape == (len(test), 3)
    np.testing.assert_allclose(expected, warm.predict_proba(test), atol=2e-5)
    np.testing.assert_allclose(expected[[3]], warm.predict_proba(test.iloc[[3]]), atol=2e-5)
    assert not warm.engine_.model_.has_cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP check")
@pytest.mark.parametrize("mode", ["features", "rows"])
def test_selective_precision_policies(tiny_checkpoint, table, mode):
    """Keep column autocast separate from the other stages, including cached calls."""
    x, y, test = table
    cold = SelectiveClassifier(
        tiny_checkpoint, active_rows=17, sampling="cycle", memory=mode, pool=True,
        use_amp=True, fp32_columns=True, n_estimators=2, device="cuda",
    ).fit(x, y)
    warm = clone(cold).set_params(cache=True).fit(x, y)
    cfg = cold.engine_.inference_config_
    assert not cfg.COL_CONFIG.use_amp and cfg.ROW_CONFIG.use_amp and cfg.ICL_CONFIG.use_amp
    expected = cold.predict_proba(test)
    np.testing.assert_allclose(expected, warm.predict_proba(test), atol=0.003)
    # Also cover the reverse transition used in the crossed ablation.
    cfg.update_from_dict({"COL_CONFIG": {"use_amp": True}, "ROW_CONFIG": {"use_amp": False}})
    assert np.isfinite(cold.predict_proba(test)).all()


@pytest.mark.parametrize("mode", ["features", "rows"])
@pytest.mark.parametrize("metric", ["l2", "nca"])
def test_metric_cache_cold_parity(tiny_checkpoint, table, mode, metric):
    """Exercise real support-only metric updates and reuse across query batches."""
    x, y, test = table
    x = pd.concat((x, x), ignore_index=True)
    y = np.tile(y, 2)
    cold = SelectiveClassifier(
        tiny_checkpoint, active_rows=17, sampling="cycle", memory=mode, pool=True, pool_metric=metric,
        n_estimators=4, device="cpu", sample_seed=17,
    ).fit(x, y)
    warm = clone(cold).set_params(cache=True).fit(x, y)
    expected = cold.predict_proba(test)
    assert warm.cache_bytes_ > 0
    np.testing.assert_allclose(expected, warm.predict_proba(test), atol=2e-5)
    np.testing.assert_allclose(expected[[7]], warm.predict_proba(test.iloc[[7]]), atol=2e-5)
    for group in warm.caches_.values():
        for state in group:
            weights = state.votes.precision
            assert torch.allclose(weights, torch.ones_like(weights)) == (metric == "l2")
    with pytest.raises(ValueError, match="metric"):
        clone(cold).set_params(pool=False).fit(x, y)

@pytest.mark.parametrize("groups,pool", [(2, False), (4, False), (4, True)])
def test_region_routing_has_one_context_per_view_and_one_full_index(tiny_checkpoint, table, groups, pool):
    x, y, test = table
    model = SelectiveClassifier(
        tiny_checkpoint, active_rows=13, sampling="regions", memory="features", n_estimators=4,
        n_regions=groups, device="cpu", sample_seed=345, pool=pool,
    )
    cold = model.fit(x, y)
    warm = clone(model).set_params(cache=True).fit(x, y)
    assert cold.n_views_ == warm.n_views_ == 4
    assert cold.regions_ is None and cold.cache_bytes_ == 0
    assert len(warm.regions_.owner) == len(x)
    contexts = [c for group in warm.caches_.values() for c in group]
    assert len(contexts) == 4 and all(c.active.train_shape[1] == 13 for c in contexts)
    assert warm.cache_bytes_ > sum(c.storage_bytes for c in contexts)
    expected = cold.predict_proba(test)
    np.testing.assert_allclose(warm.predict_proba(test), expected, atol=2e-5)
    np.testing.assert_allclose(warm.predict_proba(test.iloc[[2, 5, 2]]), expected[[2, 5, 2]], atol=2e-5)
    np.testing.assert_allclose(cold.predict_proba(test.iloc[[5]]), expected[[5]], atol=2e-5)
    for model in (cold, warm):
        gen = model.engine_.ensemble_generator_
        gen.ensemble_configs_ = dict(reversed(list(gen.ensemble_configs_.items())))
        np.testing.assert_allclose(model.predict_proba(test), expected, atol=2e-5)
    # Fitting again with a full budget must release the earlier regional index.
    warm.set_params(active_rows=len(y)).fit(x, y)
    assert warm.regions_ is None and not warm.caches_ and warm.dense_
    dense = TabICLClassifier(
        model_path=tiny_checkpoint, n_estimators=4, allow_auto_download=False, device="cpu",
        kv_cache=True, use_amp=False, use_fa3=False,
    ).fit(x, y)
    np.testing.assert_allclose(warm.predict_proba(test), dense.predict_proba(test), atol=1e-6)


@pytest.mark.parametrize("memory,groups", [("rows", 4), ("features", 0), ("features", 3), ("features", 8)])
def test_incompatible_region_models_fail_early(tiny_checkpoint, table, memory, groups):
    x, y, _ = table
    with pytest.raises(ValueError, match="(Region|regions)"):
        SelectiveClassifier(
            tiny_checkpoint, active_rows=19, sampling="regions", memory=memory, n_estimators=4,
            n_regions=groups, device="cpu",
        ).fit(x, y)

@pytest.mark.parametrize("policy", ["soft", "hard", "top2", "mass90"])
@pytest.mark.parametrize("norm", ["none", "power"])
def test_one_view_estimator_cached_and_independent(tiny_checkpoint, table, policy, norm):
    x, y, test = table
    clf = PartitionClassifier(
        tiny_checkpoint, active_rows=12, n_regions=4, allocation="cover", routing=policy,
        sample_seed=223, normalization=norm, device="cpu",
    ).fit(x, y)
    cached = clone(clf).set_params(cache=True).fit(x, y)
    assert cached.n_contexts_ == 4
    assert clf.support_slots_ == clf.unique_support_ == 48
    assert cached.cache_bytes_ > clf.cache_bytes_ > 0
    assert cached.support_ is None and cached.labels_ is None
    probabilities = clf.predict_proba(test)
    packed = clone(clf).set_params(context_batch_size=4).fit(x, y)
    np.testing.assert_allclose(packed.predict_proba(test), probabilities, atol=2e-5)
    np.testing.assert_allclose(packed.predict_proba(test.iloc[[2]]), probabilities[[2]], atol=2e-5)
    weights = clf.context_weights(test)
    assert weights.shape == (len(test), 4)
    assert np.isfinite(weights).all()
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
    if policy in ("hard", "top2"):
        assert np.all((weights > 0).sum(1) == (1 if policy == "hard" else 2))
    indices = [2, 5, 7, 2]
    np.testing.assert_allclose(cached.context_weights(test.iloc[indices]), weights[indices], atol=1e-5)
    np.testing.assert_allclose(cached.predict_proba(test.iloc[indices]), probabilities[indices], atol=2e-5)
    np.testing.assert_allclose(clf.predict_proba(test.iloc[[3]]), probabilities[[3]], atol=2e-5)
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(cached.predict(test), cached.classes_[probabilities.argmax(1)])


@pytest.mark.parametrize("cached", [False, True])
def test_partition_dense_fallback(tiny_checkpoint, table, cached):
    x, y, test = table
    clf = PartitionClassifier(tiny_checkpoint, active_rows=51, cache=cached, device="cpu").fit(x, y)
    original = TabICLClassifier(
        model_path=tiny_checkpoint, use_amp=False, allow_auto_download=False, n_estimators=1, device="cpu",
        use_fa3=False, kv_cache=cached,
    ).fit(x, y)
    assert clf.support_slots_ == 51 and clf.n_contexts_ == 1
    assert bool(clf.cache_bytes_) == cached
    np.testing.assert_allclose(clf.predict_proba(test), original.predict_proba(test), atol=1e-6)
    np.testing.assert_array_equal(clf.context_weights(test), np.ones((len(test), 1)))
    with pytest.raises(ValueError):
        clone(clf).set_params(n_regions=3).fit(x, y)
