"""A800: python -m pytest tests/test_selective_repeatability.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_repeatability import Repeatability, _ratio, _average
from tabicl._model._anchor_posterior import RowMessage


def test_energy_identity_and_endpoint() -> None:
    a, b = torch.randn(2, 30, 4)
    assert _ratio(a, a) == 1.
    assert _ratio(a, -a) == 0.
    assert _ratio(a, torch.zeros_like(a)) == 0.
    ref = 1. - ((a - b).square().sum(1) / (a + b).square().sum(1))
    torch.testing.assert_close(_ratio(a, b, 1), ref.clamp(0., 1.))
    with pytest.raises(ValueError):
        _ratio(a, b[1:])


@pytest.mark.parametrize("n", [41, 53, 94])
def test_fold_and_query_independence(n: int) -> None:
    k = 41
    torch.manual_seed(n)
    order, h = torch.randperm(k), torch.randn(n, 14)
    a = torch.randn(n, 5)
    b = a + torch.randn_like(a)
    hold, fixed = order.tensor_split(2)
    data = Repeatability.fit(h, a, b, (a + b) / 2, k, order)
    c = a.clone()
    c[hold] *= -4
    hack = Repeatability.fit(h, c, b, (c + b) / 2, k, order)
    if n > k:
        d = a.clone()
        d[-1] *= -4
        tail = Repeatability.fit(h, d, b, (d + b) / 2, k, order)
    for tag in ("marginal", "residual", "probability", "signal", "local"):
        value = getattr(data, tag)
        assert (0. <= value).all() and (value <= 1.).all()
        torch.testing.assert_close(value[fixed], getattr(hack, tag)[fixed])
        if n > k:
            torch.testing.assert_close(value[:-1], getattr(tail, tag)[:-1])
        out = data.apply(h[None], tag)
        assert (out.norm(dim=-1) <= h.norm(dim=-1) + 1.e-6).all()


def test_combination_requires_common_masks() -> None:
    order = torch.arange(21)
    a = RowMessage(torch.randn(27, 4), 21, .5, fold_order=order)
    b = RowMessage(torch.randn(27, 4), 21, .5, fold_order=order)
    torch.testing.assert_close(2 * _average(a, b).scores, a.scores + b.scores)
    b.fold_order = order.flip(0)
    with pytest.raises(ValueError):
        _average(a, b)
