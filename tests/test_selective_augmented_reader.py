"""A800: python -m pytest tests/test_selective_augmented_reader.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

from sklearn.base import clone
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_augmented_reader as readers
import _selective_delivery as study
import measure_selective_augmented as entry
from _selective_signal import _write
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
        model = clone(readers.AugmentedReader("fixture", 155, kind=kind, strength=strength, device="cpu"))
        model.metric_steps = 0
        model._fit_view(engine, "first", x, y)
        assert isinstance(model.posterior_, readers._RelPrior)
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


@pytest.mark.parametrize("kind", ["orbit"])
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
        assert study._parse("fullorbit") == ("fullorbit", 100)
        assert study._parse("orbitinput25") == ("orbitinput", 25)
        assert study._estimator(None, "bareroot25", 1000, 37).active_rows == 250
        assert study._estimator(None, "comboresolution25", 1000, 37).active_rows == 250
    assert study.TERMS == controls
    with pytest.raises(ValueError):
        study._parse("orbitinput25")
    with pytest.raises(ValueError):
        readers.FullAugmented("fixture", 620, strength="resolution").fit(None, None)
    engine, x, y, _ = _sample()
    with pytest.raises(ValueError):
        readers.AugmentedReader("fixture", 155, kind="unknown")._fit_view(engine, "first", x, y)


def test_crossfit_masks_held_labels_and_zero_width_reduces_to_union():
    _, x, y, q = _sample()
    a, b = x[480:], y[480:]
    first = readers._posterior("orbit", x[:480], y[:480], 3, 27, a, b, 0)
    changed = b.clone()
    held = first.order.chunk(2)[1]
    changed[held] = (b[held] + 1) % 3
    second = readers._posterior("orbit", x[:480], y[:480], 3, 27, a, changed, 0)
    assert first.cells.width > 0
    torch.testing.assert_close(first.active[held], second.active[held])
    torch.testing.assert_close(first.read(q)[:1], first.read(q[:1]))
    assert first.read(a, len(a)) is first.active
    with pytest.raises(ValueError):
        first.read(q, 1)
    x = torch.randn(x.shape, generator=torch.Generator().manual_seed(6))
    args = (x[:480], y[:480], 3, 27, x[480:], b, 0)
    single = readers._posterior("orbit", *args)
    ref = readers._KeyPrior.compile(*args, moments=True)
    assert single.cells.width == 0
    torch.testing.assert_close(single.active, ref.active)
    torch.testing.assert_close(single.read(q), ref.read(q))
