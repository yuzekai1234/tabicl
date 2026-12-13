"""A800: python -m pytest tests/test_selective_compact_reader.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

from sklearn.base import clone
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_compact_reader as readers
import _selective_delivery as study
import measure_selective_extension as entry
from _selective_signal import _write
from _selective_sorted_memory import SortedPrior
from tabicl.selective import AnchorClassifier


def _sample() -> tuple:
    rng = torch.Generator().manual_seed(375)
    x = torch.randint(20, (620, 8), generator=rng).float()
    q = torch.randint(20, (7, 8), generator=rng).float()
    y = torch.randint(3, (620,), generator=rng).float()
    engine = SimpleNamespace(classes_=[0, 1, 2], ensemble_generator_=None, device_="cpu", n_classes_=3, n_features_in_=8)
    return engine, x, y, q


@pytest.mark.parametrize("kind", [*readers.KINDS, "bare"])
def test_metered_reader_output_only_and_write_share_ids(kind: str) -> None:
    engine, x, y, q = _sample()
    scores, ids = None, None
    h = torch.randn(1, 155 + len(q), 12, generator=torch.Generator().manual_seed(14))
    for strength in ("variance", "resolution", "off", "input"):
        model = clone(readers.CompactReader("fixture", 155, kind=kind, strength=strength, device="cpu"))
        model.metric_steps = 0
        model._fit_view(engine, "first", x, y)
        assert isinstance(model.posterior_, SortedPrior) == (kind != "bare")
        assert not len(model.probes_) and model.groups_ is None and model.n_contexts_ == 1
        assert model.blend == (0. if strength == "input" else .25)
        batch = torch.cat([x[model.ids_], q])
        message = model._message(batch, len(model.ids_))
        if scores is None:
            scores, ids = message.scores, model.ids_
        torch.testing.assert_close(model.ids_, ids)
        torch.testing.assert_close(message.scores, scores)
        assert model.cache_bytes_ > 0
        torch.testing.assert_close(message.scores[155:], model.posterior_.read(q))
        if strength == "off":
            assert not model.row_gain
        else:
            original = AnchorClassifier._message(model, batch, 155)
            rule = "resolution" if strength == "input" else strength
            torch.testing.assert_close(message(h), _write(h, original, rule)[0])


def test_recover_full_deep_comparator(monkeypatch) -> None:
    engine, x, y, q = _sample()
    def stub(self, X, labels):
        return self._fit_view(engine, "first", X, labels)
    monkeypatch.setattr(AnchorClassifier, "fit", stub)
    with entry._session():
        full = study._estimator(None, "fullcombo", len(y), 183)
        same = study._estimator(None, "combovariance25", len(y), 183)
        for estimator in (full, same):
            estimator.metric_steps = 0
            estimator.fit(x, y)
        assert full.shift_ is None and full.ids_.numel() == len(x)
        assert full.support_slots_ == len(x) and full.active_rows == len(x)
        torch.testing.assert_close(full.partition_, same.ids_)
        torch.testing.assert_close(full.posterior_.read(q), same.posterior_.read(q))
        assert full._forward.__func__ == study._FullEvidence._forward
        assert full.cache_bytes_ > 0


def test_patched_paths_are_scoped_and_separate_synthetic(tmp_path, monkeypatch) -> None:
    before = dict(study.TERMS)
    meta = tmp_path / "meta.csv"
    rows = [dict(dataset=k, n=v.rows, q=8) for k, v in entry.data.TASKS.items()]
    pd.DataFrame(rows).to_csv(meta, index=False)
    monkeypatch.setattr(entry, "CATALOG", meta)
    with entry._session():
        tasks = study._tasks(SimpleNamespace(collection="uci"))
        assert len(tasks) == 6
        assert [v["dataset"] for v in tasks if v["suite"] == "synthetic"] == ["SecondaryMushroom"]
        assert len({v["dataset"] for v in tasks if v["strict_source"]}) == 5
        assert study._parse("treevariance50") == ("treevariance", 50)
        assert study._parse("fulltree") == ("fulltree", 100)
        assert entry.measured.__file__ == entry.__file__
        assert isinstance(study._estimator(None, "fastvariance25", 4000, 2), readers.CompactReader)
        assert study._estimator(None, "barevariance25", 4000, 2).kind == "bare"
    assert study.TERMS == before and study._estimator is readers.ORIGINAL_ESTIMATOR
    with pytest.raises(ValueError):
        study._parse("treevariance50")


def test_disallow_mismatched_controls() -> None:
    with pytest.raises(ValueError):
        readers.CompleteReader("fixture", 100, strength="variance").fit(None, None)
    engine, x, y, _ = _sample()
    with pytest.raises(ValueError):
        readers.CompactReader("fixture", 155, strength="other")._fit_view(engine, "first", x, y)
