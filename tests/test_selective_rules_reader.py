"""A800: python -m pytest tests/test_selective_rules_reader.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_augmented_reader as readers
import _selective_delivery as study
import measure_selective_rules as entry
from tabicl.selective import AnchorClassifier


def _sample() -> tuple:
    rng = torch.Generator().manual_seed(375)
    x = torch.randint(3, (620, 8), generator=rng).float()
    q = torch.randint(3, (7, 8), generator=rng).float()
    y = torch.randint(3, (620,), generator=rng).float()
    engine = SimpleNamespace(classes_=[0, 1, 2], device_="cpu", n_classes_=3, n_features_in_=8,
                             ensemble_generator_=None)
    return engine, x, y, q


@pytest.mark.parametrize("kind", ["rules"])
def test_recover_full_deep_comparator(kind: str, monkeypatch) -> None:
    engine, x, y, q = _sample()
    def stub(self, X, labels):
        return self._fit_view(engine, "first", X, labels)
    monkeypatch.setattr(AnchorClassifier, "fit", stub)
    with entry._session():
        full = study._estimator(None, "full" + kind, len(y), 183)
        same = study._estimator(None, kind + "variance25", len(y), 183)
        for estimator in (full, same):
            estimator.metric_steps = 0
            estimator.fit(x, y)
        assert full.shift_ is None and full.ids_.numel() == len(x)
        assert full.support_slots_ == len(x) and full.active_rows == len(x)
        torch.testing.assert_close(full.partition_, same.ids_)
        torch.testing.assert_close(full.posterior_.read(q), same.posterior_.read(q))
        assert full._forward.__func__ == study._FullEvidence._forward
        assert full.cache_bytes_ > 0


@pytest.mark.parametrize("kind", entry.KINDS)
def test_no_held_label_leakage(kind: str) -> None:
    _, x, y, q = _sample()
    a, b = x[480:], y[480:]
    original = readers._fit_cells
    with entry._session():
        first = readers._posterior(kind, x[:480], y[:480], 3, 27, a, b, 0)
        assert first.cells.rules.width
        assert (first.cells.orbit is None) == (kind == "pure")
        assert (first.tree is None) == kind.startswith("plain")
        held = first.order.chunk(2)[1]
        changed = b.clone()
        changed[held] = (b[held] + 1) % 3
        second = readers._posterior(kind, x[:480], y[:480], 3, 27, a, changed, 0)
        torch.testing.assert_close(first.active[held], second.active[held])
        torch.testing.assert_close(first.read(q)[:2], first.read(q[:2]))
        assert study._parse("orbitresolution25") == ("orbitresolution", 25)
        assert study._parse("fullrules") == ("fullrules", 100)
        assert study._estimator(None, kind + "late25", 800, 3).strength == "off"
    assert readers._fit_cells is original
    assert kind not in readers.KINDS
    with pytest.raises(ValueError):
        study._parse("fullrules")
