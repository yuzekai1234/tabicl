"""Training-population isolation. Run on A800 with pytest tests/test_rars_reg_calibration.py."""

from __future__ import annotations

import pytest
import torch

from _rars_reg_calibration import MODES, _fit, _moment, _share, coefficients
from _rars_reg_reader import _combine, _weights


# ---- Same per-fold behavior and error metric
def _make() -> tuple:
    rng = torch.Generator().manual_seed(17)

    def block(n: int) -> tuple:
        y = torch.randn(n, generator=rng, dtype=torch.float64)
        noise = torch.randn((n, 9), generator=rng, dtype=torch.float64)
        return y[:, None]+noise, y

    basis, y = block(28)
    outside, u = block(47)
    return basis, y[:17], outside, u, torch.randperm(17, generator=rng)


def test_existing_calibration_is_unchanged() -> None:
    basis, y, outside, u, order = _make()
    scores, w, _ = _fit(basis, y, outside, u, order, "old")
    original, expected = _combine(basis, y, order)
    assert torch.equal(w[-1], expected)
    assert torch.equal(scores, original)
    both = torch.cat((basis[:len(y)], outside))
    labels = torch.cat((y, u))
    actual, _ = coefficients(basis[:len(y)], y, outside, u, "total")
    # A different common scale rescales the ridge floor by at most rounding noise here.
    torch.testing.assert_close(actual, _weights(both, labels), rtol=1.e-7, atol=1.e-8)


def test_variance_matches_explicit_projected_outer_products() -> None:
    _, _, x, u, _ = _make()
    moment = _moment(x, u, u.std(correction=0))
    errors = (x-u[:, None])/u.std(correction=0)
    products = errors[:, :, None]*errors[:, None, :]
    projected = products-products.mean((1, 2), keepdim=True)
    torch.testing.assert_close(moment.value, products.mean(0))
    torch.testing.assert_close(moment.noise, projected.var(0).sum()/len(errors))
    zero = _moment(torch.zeros_like(x), torch.zeros_like(u), u.new_zeros(()))
    for name in ("contrast", "trace"):
        matrix, alpha, _ = _share(zero, zero, name)
        assert alpha == 0 and matrix.abs().sum() == 0


@pytest.mark.parametrize("mode", MODES)
def test_no_label_or_query_can_cross_the_receiver_cut(mode: str) -> None:
    basis, y, outside, u, order = _make()
    first = order.tensor_split(2)[0]
    scores, weights, notes = _fit(basis, y, outside, u, order, mode)
    assert len(notes) == 3 and all(0. <= a["share"] <= 1. for a in notes)
    torch.testing.assert_close(weights.sum(1), weights.new_ones(3))
    changed = y.clone()
    changed[first] -= torch.arange(len(first))*4.
    new, altered, _ = _fit(basis, changed, outside, u, order, mode)
    assert torch.equal(scores[first], new[first]) and torch.equal(weights[0], altered[0])
    more = basis.clone()
    more[len(y)+1:] *= 40.
    new, altered, _ = _fit(more, y, outside, u, order, mode)
    assert torch.equal(scores[:len(y)+1], new[:len(y)+1])
    assert torch.equal(weights, altered)
    with pytest.raises(ValueError):
        _fit(basis, y, outside, u, 0*order, mode)
