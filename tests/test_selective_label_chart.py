"""A800: python -m pytest tests/test_selective_label_chart.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_label_chart import Chart, MODES, _all
from tabicl._model._anchor_posterior import RowMessage


@pytest.mark.parametrize("c", [2, 4, 8])
def test_mean_and_metric_inverse(c: int) -> None:
    torch.manual_seed(c)
    h = torch.randn(100, 10)
    y = torch.arange(len(h)) % c
    y[y == 7] = 1
    fitted = Chart.fit(h, y, c)
    for i in range(c):
        if not (y == i).any():
            assert not fitted.cross[:, i].count_nonzero()
            continue
        torch.testing.assert_close(fitted.cross[:, i] * fitted.scale[i], h[y == i].mean(0) - h.mean(0))
    x = h - h.mean(0)
    g = x.T @ x / len(x)
    g.diagonal().add_(g.diagonal().mean())
    w = fitted.read
    b = w.T @ g @ w
    rho = .1 * b.diagonal().mean()
    # Solve independently over the D-dimensional displacement.
    direct = torch.linalg.solve(w @ w.T + rho * torch.linalg.inv(g), w).T
    torch.testing.assert_close(fitted.metric, direct, atol=2.e-5, rtol=3.e-5)


@pytest.mark.parametrize("c", [2, 7])
def test_visibility_and_constant_gate(c: int) -> None:
    torch.manual_seed(38)
    k = 101
    h, order = torch.randn(1, 132, 14), torch.randperm(k)
    y = torch.randint(c, (k,))
    msg = RowMessage(torch.randn(132, c), k, .5, fold_order=order)
    raw = _all(h, y, msg)
    held = order.tensor_split(2)[0]
    altered = y.clone()
    altered[held] = (altered[held] + 1) % c
    hacked = _all(h, altered, msg)
    msg.scores[-1, 1] += 8.
    later = _all(h, y, msg)
    msg.scores.zero_()
    const = _all(h, y, msg)
    for key in MODES:
        assert torch.isfinite(raw[key]).all()
        torch.testing.assert_close(raw[key][:, held], hacked[key][:, held])
        torch.testing.assert_close(raw[key][:, :-1], later[key][:, :-1])
        torch.testing.assert_close(const[key], torch.zeros_like(const[key]), atol=1.e-5, rtol=0.)


def test_invalid_chart() -> None:
    with pytest.raises(ValueError):
        Chart.fit(torch.rand(1, 5), torch.tensor([0]), 3)
