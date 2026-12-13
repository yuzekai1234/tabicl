"""A800: python -m pytest tests/test_selective_interaction_reader.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

from sklearn.base import clone
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_interaction_reader as readers
import _selective_delivery as study
import measure_selective_interactions as entry
from _selective_signal import _write
from _selective_calibrated import CalibratedAnchor
from study_selective_adaptive_keys import _scores
from tabicl.selective import AnchorClassifier


def _sample() -> tuple:
    rng = torch.Generator().manual_seed(375)
    x = torch.randint(20, (620, 8), generator=rng).float()
    q = torch.randint(20, (7, 8), generator=rng).float()
    y = torch.randint(3, (620,), generator=rng).float()
    engine = SimpleNamespace(classes_=[0, 1, 2], ensemble_generator_=None, device_="cpu", n_classes_=3, n_features_in_=8)
    return engine, x, y, q


@pytest.mark.parametrize("kind", readers.KINDS)
def test_equal_logits_and_folds_at_measured_width(kind: str) -> None:
    engine, x, y, q = _sample()
    state = []
    for treatment in readers.RULES:
        model = clone(readers.InteractionReader("fixture", 155, kind=kind, treatment=treatment, device="cpu"))
        model.metric_steps = 0
        model._fit_view(engine, "first", x, y)
        assert model.cache_bytes_ > 0
        assert len(model.probes_) == 0 and model.groups_ is None and model.n_contexts_ == 1
        assert model.blend == (0. if treatment == "input" else .25)
        batch = torch.cat((x[model.ids_], q))
        m = model._message(batch, 155)
        if treatment != "late":
            old = AnchorClassifier._message(model, batch, 155)
            h = torch.randn(1, 162, 10, generator=torch.Generator().manual_seed(129))
            torch.testing.assert_close(m(h), _write(h, old, "variance")[0])
        else:
            assert model.row_gain == 0.
        state.append((model.ids_, m.scores, m.fold_order))
        torch.testing.assert_close(state[0], state[-1])
    if kind in ("pair", "union"):
        legacy = CalibratedAnchor("fixture", 155, device="cpu", keys=True, moments=kind == "union", rule="off")
        legacy.metric_steps = 0
        legacy._fit_view(engine, "first", x, y)
        torch.testing.assert_close(legacy._message(batch, 155).scores, m.scores)
    else:
        keep = torch.ones(len(x), dtype=torch.bool)
        keep[model.ids_] = False
        actual = _scores(x[keep], y[keep], 3, 17, x[model.ids_], y[model.ids_], q, 0)
        torch.testing.assert_close(actual[kind].scores, m.scores)


@pytest.mark.parametrize("kind", ["pair", "third"])
def test_same_quarter_partition_for_full_output_control(kind: str, monkeypatch) -> None:
    engine, x, y, q = _sample()
    def stub(self, X, labels):
        return self._fit_view(engine, "first", X, labels)
    monkeypatch.setattr(AnchorClassifier, "fit", stub)
    initial = dict(study.ORIGINAL)
    with entry._session():
        full = study._estimator(None, "full" + kind, len(x), 291)
        part = study._estimator(None, "bare" + kind + "variance25", len(x), 291)
        assert isinstance(full, study._FullEvidence)
        for model in (full, part):
            model.metric_steps = 0
            model.fit(x, y)
        assert full.cache_bytes_ > 0 and full._forward.__func__ == study._FullEvidence._forward
        torch.testing.assert_close(full.partition_, part.ids_)
        torch.testing.assert_close(full.posterior_.read(q), part.posterior_.read(q))
        assert full.shift_ is None and full.support_slots_ == len(y)
        assert entry.entry.measured.__file__ == entry.__file__
        assert study._parse("fullcombo") == ("fullcombo", 100)
        assert study._parse("barepairvariance50") == ("barepairvariance", 50)
        assert isinstance(study._estimator(None, "combovariance25", 800, 7), readers.compact.CompactReader)
    assert study.ORIGINAL == initial


def test_reject_invalid_options() -> None:
    engine, x, y, _ = _sample()
    with pytest.raises(ValueError):
        readers.InteractionReader("fixture", 155, kind="invalid")._fit_view(engine, "first", x, y)
    with pytest.raises(ValueError):
        readers.FullInteraction("fixture", 155).fit(x, y)
