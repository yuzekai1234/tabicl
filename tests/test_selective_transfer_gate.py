"""A800: python -m pytest tests/test_selective_transfer_gate.py."""

from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_transfer_gate import Audit, _fit_residuals, _gain
from tabicl._model._anchor_fold import FoldBank, FoldGeometry
from tabicl._model._anchor_posterior import RowMessage


def _fixture() -> tuple:
    gen = torch.Generator().manual_seed(962)
    x = torch.randn(890, 8, generator=gen)
    h = torch.randn(201, 24, generator=gen)
    y = (x[:, 0] > 0).long()
    order = torch.randperm(201, generator=gen)
    geo = FoldGeometry.fit(x[201:], y[201:].float(), 2, 13, "none", 0, False)
    return geo, x[:201], y[:201].float(), h, order


@pytest.mark.parametrize("side", (0, 1))
def test_no_own_label_in_gain_at_fixed_input(side: int) -> None:
    geo, x, y, h, order = _fixture()
    held = order.tensor_split(2)[side]
    ref = Audit.build(FoldBank.build(geo, x, y), order, 2)
    y[held] = 1. - y[held]
    alt = Audit.build(FoldBank.build(geo, x, y), order, 2)
    for first, second in zip(ref.samples[side], alt.samples[side]):
        torch.testing.assert_close(first, second)
    a, b = ref.estimate(h), alt.estimate(h)
    for key, value in vars(a).items():
        torch.testing.assert_close(value[side], getattr(b, key)[side])
    seq = RowMessage(torch.zeros(217, 2), len(y), .5, fold_order=order)
    g = a.weights("conditional", seq)[0, :, 0]
    torch.testing.assert_close(g[held], a.conditional[side].expand(len(held)))
    torch.testing.assert_close(g[len(y):], a.conditional[2].expand(len(g) - len(y)))


def test_decreasing_risk_and_no_signal() -> None:
    gen = torch.Generator().manual_seed(59)
    y = torch.arange(400) % 2
    hot = F.one_hot(y, 2).float()
    h = torch.randn(400, 9, generator=gen)
    fit, val = torch.arange(400).chunk(2)
    for p, expect in ((hot, 1.), (1. - hot, 0.), (hot * 0. + .5, 0.)):
        stats = _fit_residuals(h, y, p, torch.tensor([300., 100.]), fit, val)
        result = _gain(torch.stack([stats, stats]))
        for key in ["marginal", "conditional", "coefficient", "reliability"]:
            torch.testing.assert_close(getattr(result, key), torch.full((3,), expect), atol=5.e-4, rtol=5.e-4)


def test_hidden_linear_competition() -> None:
    n = 800
    y = torch.arange(n) % 2
    true = F.one_hot(y, 2).float()
    p = true * .6 + .2
    h = torch.zeros(n, 64)
    h[:, :2] = true
    fit, val = torch.arange(n).chunk(2)
    real = _fit_residuals(h, y, p, torch.ones(2), fit, val)
    assert real[1, 0] < real[0, 0] * .01
    assert torch.isfinite(_gain(real[None].expand(2, -1, -1)).linear).all()


def test_empty_invalid_shapes() -> None:
    with pytest.raises(ValueError):
        _gain(torch.zeros(1, 2, 3))
    geo, x, y, h, order = _fixture()
    with pytest.raises(ValueError):
        Audit.build(FoldBank.build(geo, x, y), order[:7], 2)
