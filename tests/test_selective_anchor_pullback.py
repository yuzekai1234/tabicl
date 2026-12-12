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


@pytest.mark.parametrize("budget", ["none", "low"])
def test_cross_read_excludes_each_active_labels_and_shares_query_reference(budget):
    from tabicl._model._anchor_posterior import OmittedPrior

    gen = torch.Generator().manual_seed(775)
    x = torch.randn(549, 8, generator=gen)
    y = torch.randint(3, (510,), generator=gen)
    k, seed = 101, 113

    def fit(labels):
        return OmittedPrior.fit(x[k:510], y[k:], 3, seed, budget, steps=3, anchors=(x[:k], labels))

    prior = fit(y[:k])
    target = torch.cat((x[:k], x[510:]))
    z = prior.read(target, k)
    torch.testing.assert_close(prior.read(x[510:]), z[k:])
    torch.testing.assert_close(prior.read(x[[536, 520]]), z[k:][[26, 10]])
    changed = y[:k].clone()
    inside, outside = prior.halves
    changed[inside] = (changed[inside] + 1) % 3
    other = fit(changed)
    after = other.read(target, k)
    torch.testing.assert_close(after[inside], z[inside])
    assert not torch.allclose(after[outside], z[outside])
    torch.testing.assert_close(other.reader.weights, prior.reader.weights)
    assert len(prior.tensors()) > len(prior.index.tensors()) + len(prior.companion.tensors())
    with pytest.raises(ValueError, match="prefix"):
        prior.read(target, k - 1)
    with pytest.raises(ValueError, match="active"):
        OmittedPrior.fit(x[k:510], y[k:], 3, seed, "none", steps=3, anchors=(x[:1], y[:1]))


def test_constant_hidden_has_no_write_despite_roundoff():
    """Replicated float32 rows need not equal their rounded mean."""
    from tabicl._model._anchor_posterior import Pullback

    gen = torch.Generator().manual_seed(155)
    h = torch.randn(1, 32, generator=gen).expand(149, -1).contiguous()
    scores = torch.randn(len(h), 3, generator=gen)
    model = Pullback.fit(h, scores)
    assert torch.count_nonzero(model.read) == torch.count_nonzero(model.write) == 0
    assert not model.message(h, scores).any()


@pytest.mark.parametrize("budget", ["none", "low"])
def test_leave_one_out_posterior_cannot_use_own_label(budget):
    from tabicl._model._anchor_posterior import OmittedPrior

    gen = torch.Generator().manual_seed(132)
    x = torch.randn(567, 6, generator=gen)
    x[5] = x[7]
    y = torch.randint(3, (526,), generator=gen)
    k = 101

    def read(labels):
        return OmittedPrior.fit(
            x[k:526], y[k:], 3, 614, budget, steps=2, anchors=(x[:k], labels), leave_one_out=True,
        )

    before = read(y[:k])
    target = torch.cat((x[:k], x[526:]))
    logits = before.read(target, k)
    torch.testing.assert_close(logits[:k], before.read(x[:k], k))
    torch.testing.assert_close(logits[k:], before.read(x[526:]))
    for i in (5, 13):
        other = y[:k].clone()
        other[i] = (other[i] + 1) % 3
        after = read(other)
        torch.testing.assert_close(before.reader.weights, after.reader.weights)
        result = after.read(target, k)
        torch.testing.assert_close(result[i], logits[i])
        assert not torch.allclose(result, logits)
    with pytest.raises(ValueError, match="prefix"):
        before.read(target, k - 1)
