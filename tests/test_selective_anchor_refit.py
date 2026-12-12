"""Self-excluded calibration must be query independent and class equivariant."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_posterior import OmittedPrior


@pytest.mark.parametrize("c", [2, 4])
def test_recalibrated_priors(monkeypatch, c):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_anchor_refit import RULES, variants

    g = torch.Generator().manual_seed(80)
    u = torch.randn((521, 5), generator=g)
    y = torch.randint(c, (len(u),), generator=g)
    k = 186
    data = torch.randn((k + 20, 5), generator=g)
    labels = torch.arange(k) % c
    prior = OmittedPrior.fit(u, y, c, 2, "none", steps=0, anchors=(data[:k], labels), leave_one_out=True)
    shift = torch.linspace(-1., 1., c)
    first = dict(variants(prior, data, shift))
    second = dict(variants(prior, data[:k + 3], shift))
    assert tuple(first) == RULES
    torch.testing.assert_close(first["raw"], prior.read(data, k)[k:], rtol=0., atol=0.)
    for name in RULES:
        torch.testing.assert_close(second[name], first[name][:3], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("c", [2, 4])
def test_update_moments(monkeypatch, c):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_anchor_refit import correct

    k, n = 250, 300
    g = torch.Generator().manual_seed(47)
    x = torch.randn(n, c, 4, generator=g)
    z = torch.randn(n, c, generator=g)
    y = torch.randint(c, (k,), generator=g)
    total = torch.arange(1, c + 1) * 300
    w = (total.float() / torch.bincount(y))[y]
    output = correct(z, x, y, total)
    perm = torch.randperm(c, generator=g)
    same = correct(z[:, perm], x[:, perm], perm.argsort()[y], total[perm])
    torch.testing.assert_close(output[:, perm], same, rtol=1e-4, atol=1e-4)

    def loss(logits: torch.Tensor) -> float:
        ll = torch.nn.functional.cross_entropy(logits[:k], y, reduction="none")
        return float(w @ ll)

    assert loss(output) <= loss(z)
    with pytest.raises(ValueError):
        correct(z, x, y, total, 0.)
