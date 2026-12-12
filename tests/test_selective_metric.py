"""Regression tests for fitting diagonal precisions on support rows only."""

import pytest
import torch

from tabicl._model._metric import MetricMemory, _distances, _metric_grad


def test_log_precision_derivative_matches_autograd():
    torch.manual_seed(7)
    q, x = torch.randn(9, 6, dtype=torch.float64), torch.randn(20, 6, dtype=torch.float64)
    labels = torch.arange(len(x)) % 3
    target = torch.arange(len(q)) % 4  # one class absent from the reference population
    same = (labels[None] == target[:, None]).double()
    prior = (same.sum(1) + 1) / (len(x) + 4)
    t = torch.rand(len(q), 1, dtype=q.dtype) + 0.5
    raw = torch.randn(6, dtype=q.dtype).requires_grad_()
    weights = raw.exp()
    dist = ((q[:, None] - x[None]).square() * weights).sum(-1)
    torch.testing.assert_close(dist, _distances(q, x, weights))
    hit = ((-dist / t).softmax(1) * same).sum(1)
    loss = -(hit + 0.1 * prior).log().mean()
    grad, = torch.autograd.grad(loss, raw)
    torch.testing.assert_close(grad, _metric_grad(q, x, weights.detach(), same, prior, t))


def test_nca_column_and_query_independence():
    torch.manual_seed(4871)
    x = torch.randn(640, 10)
    y = (x[:, 0] >= 0).long()
    q = torch.randn(31, 10)
    mem = MetricMemory.fit(x, y, 2, 514)
    assert len(mem.labels) == len(y)
    assert mem.precision[0] > 2.0 and mem.precision.min() >= 0.05
    a = mem.lookup(q).complete
    b = torch.cat([mem.lookup(part).complete for part in q.split(7)])
    torch.testing.assert_close(a, b)
    diag = MetricMemory.fit(x, 1 - y, 2, 514)
    torch.testing.assert_close(mem.precision, diag.precision)
    torch.testing.assert_close(a, diag.lookup(q).complete.flip(-1))


def test_fixed_distance_control_and_constant_columns():
    x = torch.ones(137, 4)
    y = torch.arange(len(x)) % 2
    for steps in (0, 16):
        mem = MetricMemory.fit(x, y, 2, 0, steps)
        torch.testing.assert_close(mem.precision, torch.ones(4))
        assert mem.lookup(x[:10]).complete.isfinite().all()
    with pytest.raises(ValueError):
        MetricMemory.fit(x, y, 2, 0, -1)
