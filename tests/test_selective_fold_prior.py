"""Compare the one-bank deployment path to the matched cross-fitting study."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_posterior import RowMessage


@pytest.mark.parametrize("classes,budget", [(2, "none"), (3, "wide"), (8, "low")])
def test_deployed_fold_prior(monkeypatch, classes, budget):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_crossfit import Geometry
    from _selective_fold_bank import variants

    k, g = 151, torch.Generator().manual_seed(281)
    u = torch.randn((400, 5), generator=g)
    target = torch.randn((k + 17, 5), generator=g)
    target[:4] = target[13]
    target[k:k + 2] = target[12]
    y = torch.randint(classes, (len(u),), generator=g)
    labels = torch.randint(classes, (k,), generator=g)
    # Class absent from U and present only once in K.
    if classes > 2:
        y[y == 1] = 0
        labels[labels == 1] = 0
        labels[3] = 1
    geometry = Geometry.fit(u, y, classes, 41, budget, steps=2)
    expected = next(z for name, z in variants(geometry, target, labels) if name == "masked")

    def fit(truth):
        return FoldPrior.fit(u, y, classes, 41, budget, 2, (target[:k], truth))

    prior = fit(labels)
    pred = prior.read(target, k)
    torch.testing.assert_close(pred, expected, rtol=2.e-5, atol=2.e-5)
    torch.testing.assert_close(pred[:k], prior.read(target[:k], k))
    torch.testing.assert_close(pred[k:], prior.read(target[k:]))
    torch.testing.assert_close(pred[[k + 4, k, k + 2]], prior.read(target[[k + 4, k, k + 2]]))
    assert torch.isfinite(pred).all() and all(t.device == u.device for t in prior.tensors())
    with pytest.raises(ValueError):
        prior.read(target, k - 1)
    gen = torch.Generator().manual_seed(41 + 143)
    held = torch.randperm(k, generator=gen).tensor_split(2)[0]
    alternative = labels.clone()
    alternative[held] = (alternative[held] + 1) % classes
    other = fit(alternative)
    flipped = other.read(target, k)
    torch.testing.assert_close(pred[held], flipped[held], rtol=0, atol=0)
    # Hold the native, target-aware encoder output fixed in this intervention.
    from _selective_fold_projection import writes

    hidden = torch.randn((1, len(target), 19), generator=g)
    check = next(delta for name, delta in writes(hidden, pred, k, 41) if name == "same")
    actual = RowMessage(pred, k, .5, fold_order=prior.order)
    delta = actual(hidden)
    torch.testing.assert_close(delta, check, rtol=3.e-5, atol=2.e-5)
    changed = RowMessage(flipped, k, .5, fold_order=other.order)(hidden)
    torch.testing.assert_close(delta[:, held], changed[:, held], rtol=0, atol=0)
    cached = RowMessage(pred[k:], 0, .5, projection=actual.projection)
    torch.testing.assert_close(delta[:, k:], cached(hidden[:, k:]))
    with pytest.raises(ValueError, match="calibration ordering"):
        RowMessage(pred, k, .5, fold_order=prior.order[:-1])(hidden)


def test_degenerate_keys():
    x = torch.ones((320, 4))
    y = torch.zeros(320, dtype=torch.long)
    labels = torch.tensor([0, 1])
    prior = FoldPrior.fit(x, y, 2, 42, "none", 0, (x[:2], labels))
    assert torch.isfinite(prior.read(x, 2)).all()
