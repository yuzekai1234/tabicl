"""Functional controls for guided support layouts in the user-facing estimator."""

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.base import clone

from tabicl._model._partition_plan import build_partition
from tabicl._model._neighborhood_cut import neighborhood_partition
from tabicl._model._support_value import thin_partition
from tabicl._model.tabicl import TabICL
from tabicl.selective import PartitionClassifier


def test_same_value_mask_as_study():
    x, y = torch.randn(180, 5), torch.arange(180) % 3
    original = neighborhood_partition(x, y, 3, 4, 36, 42, "retain")
    reference = thin_partition(original, "value")
    planned = build_partition(x, y, 3, 4, 36, 42, "cover", "retain", "value")
    assert torch.equal(planned.ids, reference.ids)
    assert torch.equal(planned.layout.owner, reference.layout.owner)
    with pytest.raises(ValueError, match="cover"):
        build_partition(x, y, 3, 4, 36, 42, "plain", "retain", "value")


@pytest.mark.parametrize("geometry", ["axis_local", "axis_adaptive", "prior", "retain", "pca"])
def test_guidance_estimator_cache_and_tiles(tmp_path, geometry):
    config = dict(max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8, row_num_blocks=2,
                  row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2)
    model = TabICL(**config).eval()
    file = tmp_path / "toy.ckpt"
    torch.save(dict(config=config, state_dict=model.state_dict()), file)
    rng = np.random.default_rng(62)
    x, y = rng.normal(size=(200, 5)), np.arange(180) % 3
    first = PartitionClassifier(file, n_regions=2, active_rows=79, geometry=geometry, thinning="value",
                                device="cpu", context_batch_size=2, encoder="fp32")
    other = clone(first).set_params(encoder="standard", cache=True)
    first.fit(x[:180], y)
    other.fit(x[:180], y)
    assert first.support_slots_ == other.unique_support_ == 158
    assert torch.equal(first.partition_.ids, other.partition_.ids)
    q = x[180:]
    np.testing.assert_allclose(first.predict_proba(q), other.predict_proba(q), atol=3e-5)
    np.testing.assert_allclose(first.predict_proba(q[:2]), first.predict_proba(q)[:2], atol=3e-5)
    if geometry == "axis_local":
        assert first.partition_.storage_bytes >= first.partition_.layout.ordered.numel() * 4 + 180 * 5 * 4


def test_resolve_geometry_and_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    scale = importlib.import_module("benchmark_selective_scale")
    cfg = scale.argparse.Namespace(target=8192, ckpt=scale.OFFICIAL, seed=42)
    method, resolved = scale._resolve(cfg, "ta_retain_value_top2_first/1/f90", 32000, "amp")
    clf = scale._new(method, resolved, 77)
    assert (clf.geometry, clf.thinning, clf.encoder) == ("retain", "value", "first")
    assert clf.n_regions == 4 and clf.active_rows == 7200
    with pytest.raises(ValueError):
        scale._resolve(cfg, "t4_invalid_top2_first/1/f90", 32000, "amp")
