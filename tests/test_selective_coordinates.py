"""Validate rank ties, support-only normalization and per-row displacement constraints."""

from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("classes", [2, 3, 10])
def test_support_coordinates(monkeypatch, classes):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from _selective_coordinates import RULES, _cdf, writes

    n, k = 144, 88
    gen = torch.Generator().manual_seed(204)
    h = torch.randn(1, n, 32, generator=gen)
    scores = torch.randn(n, classes, generator=gen)
    scores[-2:] *= 100.
    scores[12:16] = scores[1]
    assert _cdf(scores, k)[13, 0] == _cdf(scores, k)[1, 0]
    assert _cdf(scores, k).min() > 0 and _cdf(scores, k).max() < 1
    out = dict(writes(h, scores, k))
    assert tuple(out.keys()) == RULES
    alt = dict(writes(h[:, :-10], scores[:-10], k))
    for name, delta in out.items():
        assert torch.isfinite(delta).all()
        torch.testing.assert_close(delta[:, :-10], alt[name], rtol=1.e-4, atol=1.e-4)
    limit = .125 * (h[0] - h[0, :k].mean(0)).norm(dim=1)
    for name in ("limit", "smooth"):
        assert (out[name][0].norm(dim=1) <= limit + 1.e-5).all()
    for _, delta in writes(torch.ones_like(h), scores, k):
        assert torch.count_nonzero(delta) == 0
