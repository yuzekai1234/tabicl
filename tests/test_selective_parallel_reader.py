"""A800: python -m pytest tests/test_selective_parallel_reader.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

from sklearn.base import clone
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_parallel_reader as readers
import _selective_delivery as study
import measure_selective_parallel as entry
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


@pytest.mark.parametrize("kind", [k for k in readers.KINDS if k != "fused"])
def test_metered_reader_output_only_and_write_share_ids(kind: str) -> None:
    engine, x, y, q = _sample()
    scores, ids = None, None
    h = torch.randn(1, 155 + len(q), 12, generator=torch.Generator().manual_seed(14))
    for strength in ("variance", "resolution", "off", "input"):
        model = clone(readers.ParallelReader("fixture", 155, kind=kind, strength=strength, device="cpu"))
        model.metric_steps = 0
        model._fit_view(engine, "first", x, y)
        assert isinstance(model.posterior_, SortedPrior) == (kind in readers.DISJOINT)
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


@pytest.mark.parametrize("kind", ["uniform", "vector", "sparse", "isotropic"])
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


@pytest.mark.parametrize("mode", ["cpu", "cuda", "fused"])
def test_joined_shadow_matches_serial(mode):
    if mode != "cpu" and not torch.cuda.is_available():
        pytest.skip("Needs CUDA")
    if mode == "fused":
        pytest.importorskip("triton")
    from _selective_calibrated import _KeyPrior
    engine, x, y, q = _sample()
    device = "cpu" if mode == "cpu" else "cuda"
    x, y, q = [v.to(device) for v in (x, y, q)]
    fit = (x[:465], y[:465], engine.n_classes_, 19, x[465:], y[465:], 4)
    base = _KeyPrior.compile(*fit, moments=True, keys=True)
    arm = readers._fit("fused" if mode == "fused" else "overlap", *fit)
    for a, b in zip(base.tree.tensors(), arm.tree.tensors(), strict=True):
        torch.testing.assert_close(a, b, rtol=0., atol=0.)
    torch.testing.assert_close(base.active, arm.active)
    torch.testing.assert_close(base.read(q), arm.read(q))
    with pytest.raises(ValueError):
        readers._fit("unsupported", *fit)


def test_scoped_registration_and_fused_guard():
    before = dict(study.TERMS)
    with entry._session():
        assert study._parse("isotropicvariance25") == ("isotropicvariance", 25)
        assert study._parse("fullvector") == ("fullvector", 100)
        assert study._estimator(None, "fullcomplete", 4000, 3).active_rows == 4000
        assert study._estimator(None, "bareunionresolve25", 4000, 3).active_rows == 1000
        assert study._estimator(None, "overlapresolution50", 4000, 3).active_rows == 2000
        assert entry.entry.measured.__file__ == entry.__file__
    assert before == study.TERMS
    engine, x, y, q = _sample()
    with pytest.raises(ValueError):
        readers._fit("fused", x[:465], y[:465], 3, 19, x[465:], y[465:], 2)
