"""A800 checks for representative masses and the intervention on SDPA."""

import math

import pytest
import torch

from _rars_key_measure import balance, grouped, kernel, weights
from tabicl._model import attention


# ---- Numerical duality, permutation and constraint checks
def test_kkt_and_descent() -> None:
    g = torch.Generator().manual_seed(232)
    d = torch.randn(43, 10, dtype=torch.float64, generator=g)/4.
    logits, stats = balance(d)
    w = logits.exp()
    residual = d.T @ w
    assert stats[-1] == 0. and stats[2] < 1.e-6 and w.min() > 0.
    assert (stats[1]+2*stats[3]) < stats[0]
    stationarity = d @ residual+logits
    torch.testing.assert_close(stationarity, stationarity.mean().expand_as(w), rtol=0., atol=1.e-6)
    raw, _ = balance(d.flip(0))
    torch.testing.assert_close(raw.flip(0), logits)


def test_nonuniform_two_point_solution() -> None:
    d = torch.tensor([[-1.], [2.]], dtype=torch.float64)
    w = balance(d)[0].exp()
    grid = torch.linspace(.01, 1.99, 2001, dtype=d.dtype)
    both = torch.stack((grid, 2.-grid), 1)
    loss = .5*(both @ d).flatten().square() + (both*both.log()).sum(1)
    estimate = .5*(w @ d).square().sum()+(w*w.log()).sum()
    assert estimate <= loss.min() and w[0] > w[1]


@pytest.mark.parametrize("classifier", [True, False])
def test_real_key_masses(classifier: bool) -> None:
    x = torch.randn(80, 5, generator=torch.Generator().manual_seed(791))
    y = torch.arange(80)%4 if classifier else torch.arange(80).double()
    ids = torch.arange(3, 80, 5)
    groups = y if classifier else torch.arange(80)//10
    notes = {}
    logs = weights(x, y, ids, 819, classifier, notes)
    for g in groups.unique():
        select = groups[ids] == g
        actual, shuffled = logs["balanced"][select], logs["shuffle"][select]
        torch.testing.assert_close(actual.exp().sum(), select.sum().double())
        torch.testing.assert_close(actual.sort().values, shuffled.sort().values)
    assert notes["work"]["conditional"]["matmul"] > 0
    assert notes["conditional"]["after"] <= notes["conditional"]["before"]


def test_empty_stratum_and_repeated_keys() -> None:
    x = torch.ones(22, 5)
    y = torch.arange(22)%3
    a = torch.tensor([0, 6, 1, 4, 10])
    weight, info = grouped(x, y, a)
    assert info["absent"] == 1
    torch.testing.assert_close(weight, torch.zeros_like(weight))
    with pytest.raises(ValueError):
        grouped(x, y, a.repeat(2))


# ---- Exact key-count replication for fixed vector contents
@pytest.mark.parametrize("arm", ["balanced", "zero", "early", "late_half"])
def test_broadcast_attention(arm: str) -> None:
    rng = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(1, 2, r, 8, generator=rng) for r in [7, 5, 5])
    mass = torch.tensor([1., 1., 2., 5., 1.])
    logits = q @ k.transpose(-1, -2)/math.sqrt(q.size(-1))
    bias = mass.log()
    logs = {"balanced": bias, "zero": bias*0.}
    native = attention.bounded_sdpa
    costs = {}
    with kernel(arm, logs, costs):
        for j in range(12):
            value = attention.bounded_sdpa(q, k, v, None, 0.)
            use = arm == "balanced" or (arm == "early" and j < 6) or (arm == "late_half" and j >= 6)
            expected = (logits+float(use)*bias).softmax(-1) @ v
            torch.testing.assert_close(value, expected, atol=2.e-6, rtol=1.e-5)
    assert costs[arm] == 12*7*5*2 and attention.bounded_sdpa is native
