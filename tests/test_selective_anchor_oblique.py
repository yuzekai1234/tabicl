"""Analytic low-rank distance derivative and full-memory lookup."""

import pytest
import torch

from tabicl._model._anchor_metric import MetricReader
from tabicl._model._anchor_oblique import ObliqueKeys, _gradient


def test_factor_gradient_by_autograd():
    torch.manual_seed(116)
    q, b = torch.randn(7, 5).double(), torch.randn(23, 5).double()
    hit = (torch.arange(7)[:, None] % 3 == torch.arange(23) % 3).double()
    prior = (hit.sum(1) + 1) / 26
    w = torch.randn(5, 3).double().requires_grad_()
    precision = torch.rand(5).double()
    temp = torch.rand(7, 1).double() + 2.
    d = q[:, None] - b
    dist = (d.square() * precision).sum(2) + (d @ w).square().sum(2)
    loss = -(((-dist / temp).softmax(1) * hit).sum(1) + .1 * prior).log().mean()
    grad, = torch.autograd.grad(loss, w)
    torch.testing.assert_close(grad, _gradient(q, b, hit, prior, w.detach(), precision, temp))


def test_trace_budget_and_probe_exclusion():
    torch.manual_seed(301)
    x, y = torch.randn(189, 8), torch.randint(2, (189,))
    v = torch.arange(160)
    model = MetricReader.fit(x, y, 2, v, 13, "hybrid", 4)
    op = ObliqueKeys.fit(model, 44, 4, 8, energy=.04)
    assert op.projection.square().sum() <= .04 * 16 + 1e-6
    q = x[160:]
    torch.testing.assert_close(op.lookup(model, q, False, 0.), model.lookup(q, False))
    assert op.lookup(model, q, True).max() < 160
    torch.testing.assert_close(op.lookup(model, q, False)[:, 0], torch.arange(160, len(x)))
    y[160:] = 1 - y[160:]
    ref = MetricReader.fit(x, y, 2, v, 13, "hybrid", 4)
    torch.testing.assert_close(ObliqueKeys.fit(ref, 44, 4, 8, energy=.04).projection, op.projection)
    with pytest.raises(ValueError):
        op.lookup(model, q, False, -1.)
