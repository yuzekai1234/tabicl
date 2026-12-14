"""A800. python -m pytest tests/test_rars_transfer.py"""

from math import sqrt
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_similarity import widened
from _rars_trace_gain import ARMS, Design, OPTIONS


# ---- Same softmax, with a directly verifiable signed bias
def _data(seed: int = 47, n: int = 19, m: int = 26) -> tuple:
    torch.manual_seed(seed)
    rows = torch.randn(m, 16)
    active = torch.randn_like(rows)
    delta = torch.randn(m, 5) @ torch.randn(5, 16) * .3
    q, k, v = torch.randn(1, 4, m, 8), torch.randn(1, 4, n, 8), torch.randn(1, 4, n, 8)
    return rows, active, delta, torch.randperm(n), q, k, v


@pytest.mark.parametrize("method", OPTIONS)
def test_factorization(method: str) -> None:
    rows, active, d, order, q, k, v = _data()
    n = len(order)
    geom = Design.from_rows(rows, active, d, order)
    a, b = geom.factors(q, k, method, 3)
    bias = a @ b.transpose(-2, -1)
    gram = d - d[:n].mean(0)
    native = active if method == "labels" else rows
    energy = (native[:n]-native[:n].mean(0)).square().sum() + gram[:n].square().sum()
    base = q @ k.transpose(-2, -1)
    if method == "scramble":
        gram = geom.permuted
    kernel = gram @ gram[:n].T
    if method == "project":
        coef = (base[:, :, :n]*kernel[:n]).sum((-2, -1), keepdim=True) / kernel[:n].square().sum()
        coef *= kernel[:n].trace()/energy
    else:
        coef = torch.diagonal(base[..., :n, :], dim1=-1, dim2=-2).sum(-1)
        coef = (coef[..., None, None] - base[..., :n, :].sum((-2, -1), keepdim=True)/n)/energy
    sign = 0. if method in ("end", "zero") else -1. if method == "reverse" else 1.
    extra = sign*coef*kernel
    torch.testing.assert_close(bias, extra, atol=1.e-5, rtol=1.e-4)
    expect = ((base+extra)/sqrt(8)).softmax(-1) @ v
    torch.testing.assert_close(widened(q, k, v, a, b), expect, atol=1.e-5, rtol=1.e-5)


@pytest.mark.parametrize("n", (3, 7, 23))
def test_pointwise_and_null(n: int) -> None:
    x, active, d, ids, q, key, _ = _data(61, n)
    geom = Design.from_rows(x, active, d, ids)
    assert len(ARMS) == 18
    null = Design.from_rows(x, active, torch.zeros_like(d), ids)
    extra = tuple(torch.cat((t, torch.randn(31, t.size(1))*1.e4), dim=0) for t in (x, active, d))
    grown = Design.from_rows(*extra, ids)
    longer = torch.cat((q, torch.randn(1, 4, 31, 8)*1.e4), dim=2)
    for mode in OPTIONS:
        a, b = geom.factors(q, key, mode, 9)
        u, v = grown.factors(longer, key, mode, 9)
        torch.testing.assert_close((a @ b.transpose(-2, -1)), (u[:, :, :len(d)] @ v.transpose(-2, -1)))
        left, right = null.factors(q, key, mode, 9)
        assert not left.count_nonzero() and not right.count_nonzero()


def test_vanishing_energy() -> None:
    x, active, d, ids, q, k, _ = _data()
    with pytest.raises(ValueError):
        Design.from_rows(x, active[:-1], d, ids)
    for mode in ("trace", "project"):
        regular = Design.from_rows(x, active, d, ids)
        small = Design.from_rows(x, active, d*.01, ids)
        a, b = regular.factors(q, k, mode, 4)
        c, e = small.factors(q, k, mode, 4)
        assert (c @ e.transpose(-1, -2)).norm() < 1.e-3 * (a @ b.transpose(-1, -2)).norm()
