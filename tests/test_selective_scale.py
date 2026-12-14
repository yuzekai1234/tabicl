"""Unit tests for matched input selection, native budgets and tail metrics."""

from argparse import Namespace
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def scale(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("benchmark_selective_scale")


def test_auto_contexts_respect_large_native_support_and_change_precision(scale):
    args = Namespace(target=8192, ckpt=scale.OFFICIAL)
    method, p = scale._resolve(args, "pa_cover_soft/1/f100", 162355, "mixed")
    assert method == "p32_cover_soft"
    assert p.k == 5074 and 162355 <= p.k * 32 < 162355 + 32
    assert p.amp and p.fp32_columns and not p.dense_fp32_columns
    _, p = scale._resolve(args, "p4_cover_top2_pack/1/f75", 32768, "amp")
    assert p.k == 6144 and p.amp and not p.fp32_columns
    _, p = scale._resolve(args, "kv/4/0", 24000, "protected")
    assert p.k == 0 and p.n_estimators == 4 and p.dense_fp32_columns


@pytest.mark.parametrize("bad", ["pa_cover_soft/1/f0", "p4_plain_soft/2/f100", "dense/1/f75",
                                 "pa_cover_soft/1/32768", "pa_cover_soft/1/0", "p3_cover_soft/1/f50"])
def test_invalid_points_are_blocked_before_loading_the_dataset(scale, bad):
    with pytest.raises(ValueError):
        scale._resolve(Namespace(target=8192, ckpt=scale.OFFICIAL), bad, 32768, "fp32")


def test_split_digest_detects_different_order_and_roles(scale):
    left = np.arange(10)
    right = np.arange(2)
    key = scale._key("dev", "name", "0", left, right)
    assert key == scale._key("dev", "name", "0", left.astype(np.int32), right)
    assert key != scale._key("dev", "name", "0", left[::-1], right)
    assert key != scale._key("dev", "name", "1", left, right)
    assert key != scale._key("dev", "name", "0", right, left)


def test_support_based_rare_classes_and_unseen_label(scale):
    ytr = np.array(["x"] * 96 + ["y"] * 4)
    yte = np.array(["x", "y", "z"])
    pred = np.array([[.8, .2], [.5, .5], [.4, .6]])
    output = scale._reliability(ytr, yte, np.unique(ytr), pred)
    assert output["brier"] == pytest.approx((.08 + .5 + 1.52) / 3)
    assert output["tail_count"] == 2
    assert output["tail_logloss"] == pytest.approx(-np.log([.5, 1e-15]).mean())
    assert output["ece"] == pytest.approx((.2 + .5 + .6) / 3)
    with pytest.raises(ValueError, match="class order"):
        scale._reliability(ytr, yte, np.array(["y", "x"]), pred)


def test_workers_assign_whole_tasks_to_exactly_one_device(scale, tmp_path, monkeypatch):
    monkeypatch.setattr(scale, "RESULTS", tmp_path)
    (tmp_path / "meta").mkdir()
    data = [dict(dataset=f"t{i}", suite="talent", support=10000 * i, native_classes=i != 5,
                 features=i * 10, splits=1) for i in range(1, 9)]
    pd.DataFrame(data).to_csv(tmp_path / "meta/tables.csv", index=False)
    cfg = dict(catalog="meta", min_train=16384, max_native=79999, datasets=None, train_cap=32768,
               suite="talent", shards=3)
    work = [scale._work(Namespace(**cfg, shard=i)) for i in range(3)]
    assert all(work)
    assert sorted(t["dataset"] for jobs in work for t in jobs) == ["t2", "t3", "t4", "t6", "t7"]
    cfg["datasets"] = ["t5"]
    with pytest.raises(ValueError, match="unavailable"):
        scale._work(Namespace(**cfg, shard=0))

@pytest.mark.parametrize("method", ["sample", "impact"])
def test_matched_tiled_single_context(scale, tmp_path, method):
    import torch
    from tabicl._model.tabicl import TabICL

    config = dict(max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
                  row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2)
    model = TabICL(**config).eval()
    file = tmp_path / "toy.ckpt"
    torch.save(dict(config=config, state_dict=model.state_dict()), file)
    args = Namespace(target=8192, ckpt=file, seed=42)
    tag, cfg = scale._resolve(args, f"t1_{method}_fp32/1/f60", 180, "fp32")
    clf = scale._new(tag, cfg, 53).set_params(model_path=file, device="cpu")
    x = np.random.default_rng(351).normal(size=(200, 7))
    clf.fit(x[:180], np.arange(180) % 3)
    assert clf.n_contexts_ == 1
    assert clf.support_slots_ == clf.unique_support_ == len(clf.labels_) == len(clf.support_) == 108
    assert torch.bincount(clf.labels_.long()).tolist() == [36, 36, 36]
    assert clf.partition_ is None
    np.testing.assert_allclose(clf.predict_proba(x[180:]).sum(1), 1., atol=1e-5)
    with pytest.raises(ValueError):
        scale._resolve(args, f"t1_{method}_fp32/1/0", 180, "fp32")
