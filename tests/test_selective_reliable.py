"""A800: python -m pytest tests/test_selective_reliable.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_reliable import Credit, POLICIES, _diagnostics, _estimate


# ---- Each audit excludes the recipient and the audit labels themselves
def _case():
    rng = torch.Generator().manual_seed(513)
    labels = torch.randint(3, (181,), generator=rng)
    h = torch.randn(181, 11, generator=rng)
    order = torch.randperm(len(h), generator=rng)
    prior = torch.tensor([500, 210, 150])
    x = torch.randn(181, 3, 5, generator=rng)
    return order, h, labels, prior, x


def test_exclusion_and_monotonicity():
    order, h, y, u, x = _case()
    left, right = order.tensor_split(2)
    seen = []

    def design(mask):
        seen.append(mask)
        return x

    credit = Credit.estimate(order, h, y, u, design)
    for (held, source), mask in zip(((left, right), (right, left)), seen, strict=True):
        expected = torch.cat((held, source.tensor_split(2)[1]))
        torch.testing.assert_close(expected, mask)
    y2 = y.clone()
    y2[left] = (y[left] + 1) % 3
    other = Credit.estimate(order, h, y2, u, design)
    torch.testing.assert_close(other.stats[0], credit.stats[0], atol=0., rtol=0.)
    assert len(credit.details()) == 18
    for rule in POLICIES:
        w, beta = credit.weights(rule)
        assert w.shape == (3,) and beta.ndim == 0
        assert ((w >= 0.) & (w <= 1.)).all() and 0. <= beta <= 1.
    with pytest.raises(ValueError):
        credit.weights("tune")


def test_uninformative_adversarial_and_perfect_readers():
    order, h, y, u, _ = _case()
    hot = F.one_hot(y, len(u)).float()
    err = hot - hot.mean(0)
    w = torch.full_like(y.float(), 1. / len(y))
    perfect, reverse = _estimate(err, err, w), _estimate(err, -err, w)
    assert perfect[0].item() == pytest.approx(1.)
    assert reverse[0].item() == pytest.approx(-3.)
    neg = Credit(reverse.expand(3, 2, 3))
    for name in ("guard", "hard", "joint", "safe", "soft", "limit", "stop", "vote"):
        scale, alpha = neg.weights(name)
        assert (scale == 0.).all() and alpha == 0.
    good = Credit.estimate(order, h, y, u, lambda _: 4. * hot[..., None])
    assert (good.weights("guard")[0] > .9).all()
    info = _diagnostics(hot * 5., y, u)
    assert info["oof_ll"] < .02 and info["prior_tv"] > 0.
    with pytest.raises(ValueError):
        _diagnostics(hot[:-1], y, u)
