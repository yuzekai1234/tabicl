"""Transport tests on A800 via pytest tests/test_rars_reg_transport.py."""

from __future__ import annotations

import pytest
import torch

from _rars_reg_reader import _combine
from _rars_reg_transport import MODES, _gram, _step, _transport, cross


# ---- Contraction and cancellation under exact matching
@pytest.mark.parametrize("mode", ["transport", "permuted", "standard"])
def test_paired_correction(mode: str) -> None:
    gen = torch.Generator().manual_seed(184)
    z = torch.randn((11, 22), dtype=torch.float64, generator=gen)
    proxy = torch.randn((3, *z.shape), dtype=z.dtype, generator=gen)
    proxy[:, :, -2:] = 0.
    base = _gram(z)
    matched = proxy.flatten(0, 1)
    same, _ = _transport(z, proxy, matched, base, mode)
    torch.testing.assert_close(same, base)
    blank, _ = _transport(z, proxy, 0.*matched, base, mode)
    assert torch.linalg.eigvalsh(blank).min() > -1.e-12
    assert torch.linalg.eigvalsh(base-blank).min() > -1.e-12
    torch.testing.assert_close(blank, blank.T)


def test_forecast_change_budget() -> None:
    gram = torch.tensor([[1., -2.], [-2., 9.]], dtype=torch.float64)
    a, b = torch.eye(2, dtype=gram.dtype)
    val, step = _step(gram, a, b, 30)
    assert 0. < step < 1.
    diff = val-a
    torch.testing.assert_close(diff @ gram @ diff, gram[0, 0]*2/30)
    same, step = _step(gram, a, a, 30)
    assert step == 1. and torch.equal(same, a)


@pytest.mark.parametrize("mode", MODES)
def test_repeat_labels_do_not_enter_their_own_weights(mode: str) -> None:
    rng = torch.Generator().manual_seed(2000)

    def normal(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=rng, dtype=torch.float64)

    n = 15
    features = normal(n+8, 22)
    y = normal(n)
    proxy = normal(3, n, 22)
    outside, u = normal(47, 22), normal(47)
    order = torch.randperm(n, generator=rng)
    x, w, receipts = cross(features, y, proxy, outside, u, order, mode)
    assert len(receipts) == 3 and w.min() >= -1.e-12
    if mode == "old":
        scores, final = _combine(features, y, order)
        assert torch.equal(scores, x)
        assert torch.equal(final, w[-1])
    first = order.tensor_split(2)[0]
    altered = y.clone()
    altered[first] += normal(len(first))*40
    changed, coef, _ = cross(features, altered, proxy, outside, u, order, mode)
    assert torch.equal(changed[first], x[first]) and torch.equal(coef[0], w[0])
    features[n+1:] *= 100
    changed, coef, _ = cross(features, y, proxy, outside, u, order, mode)
    assert torch.equal(changed[:n+1], x[:n+1]) and torch.equal(coef, w)
    with pytest.raises(ValueError):
        cross(features, y, features[None], outside, u, order, mode)
