"""The optional candidate index never changes the active context."""

from argparse import Namespace
from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_policy import AnchorPlan


def _sample(n: int) -> tuple:
    torch.manual_seed(491)
    x = torch.randn(n, 4)
    x[-30:] = x[:30]
    y = torch.randint(0, 3, (n,)).float()
    pick = AnchorPlan.build(x, y, 3, n // 4, 13, 300, "guided")
    cal = RetrievalCalibration.fit(x, y, 3, pick.ids, pick.probes, 13, 2, False, "hybrid")
    return pick, cal


def test_distinct_addresses_and_slots():
    pick, index = _sample(1400)
    query = torch.randn(31, 4)
    exact = DistinctIndex.build(index, pick.order, "unique", 13, False)
    compact = DistinctIndex.build(index, pick.order, "unique", 13, False, 1)
    assert compact.weights.numel() == 0 and compact.inverted is not None
    assert compact.inverted.size == 1370
    assert any(t is compact.inverted.keys for t in compact.tensors())
    # All lists fit the search budget on this small support.
    a = exact.neighbors(query)
    b = compact.neighbors(query)
    torch.testing.assert_close(b, a)
    scores = torch.randn(31, 3)
    torch.testing.assert_close(compact.terms(query, scores), exact.terms(query, scores))
    for holdout in (False, True):
        cut = DistinctIndex.build(index, pick.order, "unique", 13, holdout, 1200)
        assert (cut.inverted is None) == holdout


def test_shortlisting_keeps_distinct_ids_and_query_order():
    pick, index = _sample(9000)
    compact = DistinctIndex.build(index, pick.order, "unique", 13, False, 8192)
    assert compact.inverted.ids.size(0) > 16
    query = torch.randn(55, 4)
    neighbors = compact.neighbors(query)
    assert neighbors.shape == (55, 64)
    assert (neighbors.sort(1).values.diff(dim=1) > 0).all()
    torch.testing.assert_close(neighbors, compact.neighbors(query.flip(0)).flip(0))
    assert int(neighbors.max()) < len(compact.tied.full)


def test_axis_shortcut_and_sample_plan(monkeypatch):
    pick, index = _sample(1400)
    x, y = index.x, index.y
    groups = RankGroups.fit(x, y, 3, pick.ids, pick.probes, 13)
    axis = RankGroups.fit(x, y, 3, pick.ids, pick.probes, 13, pairs=False)
    torch.testing.assert_close(groups.features(x, 3, "axis"), axis.features(x, 3, "axis"))
    from tabicl._model import _anchor_policy
    monkeypatch.setattr(_anchor_policy, "support_bank", lambda *a: pytest.fail("Unnecessary index"))
    assert AnchorPlan.build(x, y, 3, 350, 13, 300, "sample").ids.shape == (350,)


def test_inverted_constructor_options(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_selective_scale as scale

    args = Namespace(target=8192, ckpt=Path("unused"), seed=42)
    for name, budget in (("codessearch", "deep"), ("codesfast", "wide"), ("codesscan", "none")):
        method, cfg = scale._resolve(args, f"a1_guided_{name}idx_4096_first/1/f25", 25431, "amp")
        model = scale._new(method, cfg, 44)
        assert model.inverted_min_keys == 65536 and model.leaf_memory == budget
        for value in (1., True, -3):
            with pytest.raises(ValueError, match="Invalid selective"):
                model.set_params(inverted_min_keys=value).fit(None, None)
