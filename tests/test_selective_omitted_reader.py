"""A800: python -m pytest tests/test_selective_omitted_reader.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

from sklearn.base import clone
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_omitted_reader as readers
import _selective_delivery as study
import measure_selective_omitted as entry
from _selective_signal import _write
from _selective_sorted_memory import SortedPrior
from tabicl.selective import AnchorClassifier


def _sample() -> tuple:
    rng = torch.Generator().manual_seed(375)
    x = torch.randint(20, (620, 8), generator=rng).float()
    q = torch.randint(20, (7, 8), generator=rng).float()
    y = torch.randint(3, (620,), generator=rng).float()
    engine = SimpleNamespace(classes_=[0, 1, 2], device_="cpu", n_classes_=3, n_features_in_=8,
                             ensemble_generator_=None)
    return engine, x, y, q


@pytest.mark.parametrize("kind", readers.KINDS)
def test_metered_reader_output_only_and_write_share_ids(kind: str) -> None:
    engine, x, y, q = _sample()
    scores, ids = None, None
    h = torch.randn(1, 155 + len(q), 12, generator=torch.Generator().manual_seed(14))
    for strength in ("variance", "resolution", "off", "input"):
        model = clone(readers.OmittedReader("fixture", 155, kind=kind, strength=strength, device="cpu"))
        model.metric_steps = 0
        model._fit_view(engine, "first", x, y)
        assert isinstance(model.posterior_, SortedPrior) == (kind != "restored")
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


@pytest.mark.parametrize("kind", ["complete", "restored", "smaller"])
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


def test_missing_or_unexpected_arm():
    controls = study.TERMS.copy()
    with entry._session():
        assert study._parse("fullrestored") == ("fullrestored", 100)
        assert study._parse("completeinput25") == ("completeinput", 25)
        assert study._estimator(None, "bareroot25", 1000, 37).active_rows == 250
        assert study._estimator(None, "comboresolution25", 1000, 37).active_rows == 250
    assert study.TERMS == controls
    with pytest.raises(ValueError):
        study._parse("completeinput25")
    with pytest.raises(ValueError):
        readers.FullOmitted("fixture", 620, strength="resolution").fit(None, None)
    engine, x, y, _ = _sample()
    with pytest.raises(ValueError):
        readers.OmittedReader("fixture", 155, kind="unknown")._fit_view(engine, "first", x, y)


def test_deployed_restored_prior_matches_intervention():
    from _selective_key_memory import _messages

    engine, x, y, q = _sample()
    seed = 2223
    geo = readers.FoldGeometry.fit(x[:480], y[:480], engine.n_classes_, seed, "wide", 0, False)
    a, b = x[480:], y[480:]
    fitted = readers._restore(geo, a, b)
    bank = readers.FoldBank.build(geo, a, b)
    prior = _messages(bank, fitted.keys, q, {"all": fitted.keys.width})["all"]
    torch.testing.assert_close(fitted.read(torch.cat((a, q)), len(a)), prior.scores)
    torch.testing.assert_close(fitted.order, prior.fold_order)
    torch.testing.assert_close(fitted.read(q[:2]), fitted.read(q)[:2])
