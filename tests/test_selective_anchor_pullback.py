"""Properties of the active-coordinate read and write maps."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_calibration import _center


@pytest.mark.parametrize("metric", ["identity", "covariance", "inverse", "diagonal"])
def test_pullback_preserves_row_independence_and_class_symmetry(monkeypatch, metric):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_pullback import Pullback, coordinates
    from _selective_posterior import align_prior

    torch.manual_seed(953)
    hidden, scores = torch.randn(153, 16), _center(torch.randn(153, 5))
    k = 93
    fit = Pullback.fit(hidden[:k], scores[:k], metric=metric)
    full = fit.message(hidden, scores)
    torch.testing.assert_close(full, fit.message(hidden, scores, "erase") + fit.message(hidden, scores, "lift"))
    torch.testing.assert_close(full[140:], fit.message(hidden[140:], scores[140:]))
    if metric == "identity":
        torch.testing.assert_close(full, align_prior(hidden, scores, k))
    for key in ("log", "root", "smooth", "clip", "prob"):
        y = coordinates(scores, key)
        permuted = coordinates(scores.flip(1), key)
        a = Pullback.fit(hidden[:k], y[:k], metric=metric)
        b = Pullback.fit(hidden[:k], permuted[:k], metric=metric)
        torch.testing.assert_close(a.message(hidden, y), b.message(hidden, permuted), atol=2e-5, rtol=2e-5)


def test_pullback_rank_deficiency(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_pullback import Pullback

    h, scores = torch.ones(4, 9), torch.ones(4, 3)
    obj = Pullback.fit(h, scores)
    torch.testing.assert_close(obj.message(h, scores), torch.zeros_like(h))
    with pytest.raises(ValueError):
        Pullback.fit(h, scores, inverse=0.)
    with pytest.raises(ValueError):
        obj.message(h, scores[:, :2])
