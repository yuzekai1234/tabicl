"""A800: python -m pytest tests/test_selective_budget_split.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_budget_split import SplitScore
from tabicl._model._anchor_posterior import Pullback, RowMessage


def _case() -> tuple:
    rng = torch.Generator().manual_seed(76)
    h = torch.randn(1, 283, 16, generator=rng)
    z = torch.randn(283, 3, generator=rng)
    z = z - z.mean(1, keepdim=True)
    order = torch.randperm(231, generator=rng)
    return h, RowMessage(z, 231, .5, fold_order=order)


@pytest.mark.parametrize("base", [.75, 1.])
@pytest.mark.parametrize("gate", [True, False])
def test_conservation_under_linear_decoder(base: float, gate: bool) -> None:
    h, msg = _case()
    item = SplitScore.build(h, msg, base=base, gate=gate)
    k = msg.active
    chart = Pullback.fit(h[0, :k], msg.scores[:k])
    updated = chart.offset + (h[0, k:] + item.delta[0, k:] - chart.center) @ chart.read
    torch.testing.assert_close(item.predicted + item.sent, updated)
    prior = torch.randn_like(updated)
    start = item.predicted + prior
    expected = base * start + .25 * (item.scores - (item.predicted if base == 1. else 0.))
    actual = item.output(updated + prior, residual_only=base == 1.)
    torch.testing.assert_close(actual, expected)
    assert item.diagnostics(updated - item.predicted)["remainder"] <= 1. + 1.e-5
    assert msg.projection is None


def test_stationarity_and_independent_queries() -> None:
    h, msg = _case()
    item = SplitScore.build(h, msg)
    k = msg.active
    fit = Pullback.fit(h[0, :k], msg.scores[:k])
    rho = .1 * (fit.read.T @ fit.read).diagonal().mean().clamp_min(1.e-6)
    error = .25 * (item.scores - item.predicted) - .75 * item.sent
    torch.testing.assert_close(error @ fit.read.T, .75 * rho * item.delta[0, k:])
    other = SplitScore.build(h[:, :k + 1], RowMessage(msg.scores[:k + 1], k, .5, fold_order=msg.fold_order))
    torch.testing.assert_close(item.sent[:1], other.sent)
    torch.testing.assert_close(item.delta[:, :k + 1], other.delta)


def test_zero_information_and_bad_inputs() -> None:
    h, msg = _case()
    h.fill_(1.)
    instance = SplitScore.build(h, msg)
    assert not instance.sent.count_nonzero()
    with pytest.raises(ValueError):
        instance.output(h[0])
    with pytest.raises(ValueError):
        SplitScore.build(h, msg, base=0.)
