"""A800: python -m pytest tests/test_selective_resolved_estimator.py."""

from pathlib import Path
import sys
from types import SimpleNamespace

from sklearn.base import clone
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_bipartite as walk
from _selective_calibrated import CalibratedAnchor, _KeyPrior, _Resolved
from _selective_key_memory import KeyMemory, _messages
from _selective_moments import ClassMoments, GlobalEvidence
from _selective_signal import _write
from tabicl._model._anchor_fold import FoldBank, FoldGeometry
from tabicl.selective import AnchorClassifier


def _sample() -> tuple:
    rng = torch.Generator().manual_seed(375)
    x = torch.randint(20, (620, 8), generator=rng).float()
    q = torch.randint(20, (7, 8), generator=rng).float()
    y = torch.randint(3, (620,), generator=rng).float()
    engine = SimpleNamespace(classes_=[0, 1, 2], device_="cpu", n_classes_=3, n_features_in_=8)
    return engine, x, y, q


@pytest.mark.parametrize("moments", [True, False])
@pytest.mark.parametrize("keys", [True, False])
@pytest.mark.parametrize("columns", [True, False])
def test_calibrated_matches_full_interventions(keys: bool, columns: bool, moments: bool) -> None:
    engine, x, y, q = _sample()
    model = clone(CalibratedAnchor("fixture", 155, device="cpu", keys=keys, columns=columns, moments=moments))
    model.metric_steps = 0
    model._fit_view(engine, "first", x, y)
    ids = model.ids_
    keep = torch.ones(len(y), dtype=torch.bool)
    keep[ids] = False
    geo = FoldGeometry.fit(x[keep], y[keep], 3, 17, "wide", 0, False)
    bank = FoldBank.build(geo, x[ids], y[ids])
    memory = KeyMemory.fit(x[keep], y[keep], 3)
    if moments:
        memory = GlobalEvidence(ClassMoments.fit(x[keep], y[keep], 3), memory.prior, memory if keys else None)
    expected = _messages(bank, memory, q, dict(base=0, extra=memory.width))["extra" if keys or moments else "base"]
    target = torch.cat((x[ids], q))
    actual = model._message(target, len(ids))
    assert isinstance(actual, _Resolved)
    torch.testing.assert_close(actual.scores, expected.scores)
    h = torch.randn(1, len(target), 5, generator=torch.Generator().manual_seed(6))
    torch.testing.assert_close(actual(h), _write(h, expected, "resolution")[0])
    prior = model.posterior_
    torch.testing.assert_close(prior.read(q), actual.scores[-len(q):])
    torch.testing.assert_close(prior.read(q[:1]), prior.read(q)[:1], rtol=1e-4, atol=1e-4)
    assert isinstance(prior, _KeyPrior) == (keys or moments)
    assert (model.groups_ is not None) == columns
    assert len(ids) == 155 and not len(model.probes_)


def test_degenerated_controls() -> None:
    engine, x, y, q = _sample()
    ref = AnchorClassifier.from_budget("fixture", 155, device="cpu")
    ref.metric_steps = 0
    ref._fit_view(engine, "first", x, y)
    model = CalibratedAnchor.from_budget("fixture", 155, device="cpu", columns=True, rule="dual")
    model.metric_steps = 0
    model._fit_view(engine, "first", x, y)
    torch.testing.assert_close(model.ids_, ref.ids_)
    torch.testing.assert_close(model.posterior_.active, ref.posterior_.active)
    torch.testing.assert_close(model.posterior_.read(q), ref.posterior_.read(q))
    model.set_params(keys=True, columns=False, rule="off")
    model._fit_view(engine, "first", x, y)
    assert model.row_gain == 0. and model.groups_ is None and isinstance(model.posterior_, _KeyPrior)
    model.set_params(active_rows=len(x))
    model._fit_view(engine, "first", x, y)
    assert model._message(q, 0) is None and model.support_slots_ == len(x)


def test_reject_unregistered_rule() -> None:
    engine, x, y, _ = _sample()
    model = CalibratedAnchor("fixture", 155, rule="other")
    with pytest.raises(ValueError):
        model._fit_view(engine, "first", x, y)


@pytest.mark.parametrize("rule", walk.VARIANTS)
def test_walk_dispatch(rule: str) -> None:
    engine, x, y, q = _sample()
    model = CalibratedAnchor("fixture", 155, device="cpu", keys=True, moments=True, rule=rule)
    model.metric_steps = 0
    model._fit_view(engine, "first", x, y)
    batch = torch.cat((x[model.ids_], q))
    msg = model._message(batch, len(model.ids_))
    h = torch.randn(1, len(batch), 10, generator=torch.Generator().manual_seed(12))
    torch.testing.assert_close(msg(h), walk._write(h, msg, rule))


@pytest.mark.parametrize("stats,keys", [(False, False), (True, False), (True, True)])
def test_rank_only_has_no_hidden_tree(stats: bool, keys: bool, monkeypatch) -> None:
    from _selective_sorted_memory import SortedPrior

    def reject(*args, **kwargs):
        raise AssertionError("Built an unwanted vector index or tree")

    monkeypatch.setattr(FoldGeometry, "fit", reject)
    engine, x, y, q = _sample()
    model = clone(CalibratedAnchor("fixture", 155, device="cpu", rule="root", moments=stats,
                                   keys=keys, sorted_only=True))
    model._fit_view(engine, "first", x, y)
    assert isinstance(model.posterior_, SortedPrior)
    assert model.groups_ is None and len(model.ids_) == 155 and len(model.probes_) == 0
    bank = model.posterior_.index
    assert (bank.evidence is not None) == stats
    if stats:
        assert (bank.evidence.exact is not None) == keys
    msg = model._message(torch.cat([x[model.ids_], q]), len(model.ids_))
    torch.testing.assert_close(msg.scores[155:], model.posterior_.read(q))
    assert model.row_gain == .5
