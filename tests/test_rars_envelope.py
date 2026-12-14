"""Analytical RARS score envelopes. Run on A800 after archiving predictions.

    python -m pytest -q tests/test_rars_envelope.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("catboost")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 protocol")

from audit_rars_envelope import accuracy_curve, identity_changes, interval, loss_curves, rank_curves
from study_rars_frame import _copula, walsh


# ---- Exact brute force on deliberately small tied endpoints
def _example(c: int, seed: int = 6, device: str = "cuda") -> tuple:
    gen = torch.Generator(device=device).manual_seed(seed)
    y = torch.arange(37, device=device) % c
    x, z = torch.randint(-3, 4, (2, len(y), c), device=device, generator=gen).double()
    x[0] = z[0] = 1.
    x[3, 0], x[3, -1] = 4., 4.
    z[4] = -x[4]
    return x, z, y


def _grid(n: int) -> torch.Tensor:
    # Include internal boundaries as well as points strictly inside each open bin.
    return torch.arange(1, 8*n, dtype=torch.double, device="cuda")/(8*n)


def _assert(curve: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> None:
    n = curve.size(1)-2
    idx = (t*n).floor().long()
    assert torch.all(curve[0, idx] <= obs+1.e-12)
    assert torch.all(curve[1, idx] >= obs-1.e-12)
    assert torch.all(curve[0] <= curve[1])


@pytest.mark.parametrize("c", [2, 4, 8])
@pytest.mark.parametrize("seed", [11, 75])
def test_analytic_decision_interval(c, seed):
    x, z, y = _example(c, seed)
    n = 32
    t = _grid(n)
    score = (1.-t)*x[:, :, None] + t*z[:, :, None]
    obs = (score.argmax(1) == y[:, None]).double().mean(0)
    curve = accuracy_curve(y, x, z, n)
    _assert(curve, t, obs)
    for i, inp in enumerate((x, z)):
        assert curve[0, i-2] == curve[1, i-2] == (inp.argmax(1) == y).double().mean()
    prob = dict(late=(x*.4+z*.6).softmax(1), proposed=z.softmax(1))
    a = identity_changes(y, prob, x, z)
    assert a["rounding"] == 0
    assert np.isclose(a["common_delta"]+a["other_delta"],
                      float(((z.argmax(1) == y).double()-(prob["late"].argmax(1) == y).double()).mean()))


@pytest.mark.parametrize("seed", [11, 23, 87, 109])
def test_pairwise_bounds(seed):
    x, z, y = _example(2, seed)
    pred = dict(late=(.4*x+.6*z).float().softmax(1), proposed=z.float().softmax(1))
    n = 32
    t = _grid(n)
    curves, info = rank_curves(y, x, z, pred, bins=n, tile=45)
    simple, stats = rank_curves(y, x, z, pred, bins=n, tile=10_000)
    assert stats == info
    for name, curve in curves.items():
        assert torch.equal(simple[name], curve)
        a, b = ((x[:, 1]-x[:, 0], z[:, 1]-z[:, 0]) if name == "logit"
                else (x.softmax(1)[:, 1], z.softmax(1)[:, 1]))
        s = (1.-t)*a[:, None] + t*b[:, None]
        diff = s[y == 1, None, :] - s[y == 0][None]
        obs = (diff.sign()+1.).mean((0, 1))/2.
        _assert(curve, t, obs)
        for j, inp in enumerate((a, b)):
            edges = inp[y == 1][:, None]-inp[y == 0][None]
            assert torch.isclose(curve[0, j-2], (edges.sign()+1.).mean()/2.)


def test_constant_tie_is_half():
    x, _, y = _example(2)
    x.zero_()
    p = x.softmax(1)
    fields, marks = rank_curves(y, x, x, dict(late=p, proposed=p), bins=8)
    assert marks["common"] == 0.
    for v in fields.values():
        assert torch.all(v == .5)
    assert torch.all(accuracy_curve(y, x, x) == (y == 0).double().mean())


@pytest.mark.parametrize("c", [3, 6])
def test_loss_tangent_is_a_lower_bound(c):
    x, z, y = _example(c)
    n = 64
    curves = loss_curves(y, x, z, n)
    t = _grid(n)
    for key, curve in curves.items():
        if key == "logit":
            score = (1.-t)*x[:, :, None] + t*z[:, :, None]
            loss = -score.log_softmax(1)
        else:
            q = (1.-t)*x.softmax(1)[:, :, None] + t*z.softmax(1)[:, :, None]
            loss = -q.log()
        observed = loss[torch.arange(len(y)), y].mean(0)
        mid = (t*n).floor().long()
        support = curve[0, mid] + curve[1, mid]*(t-(mid.double()+.5)/n)
        lo, hi = interval(curve.cpu().numpy(), "logloss")
        assert lo <= observed.min()+1.e-12 <= hi+2.e-12
        assert torch.all(support <= observed+1.e-12)


# ---- Joint class information without label directions
def test_balanced_frame():
    device = torch.device("cuda")
    f = walsh(600, 512, device, 5119)
    assert not f.double().sum(1).any()
    for block in f.split(511):
        assert torch.allclose(block @ block.T, torch.eye(len(block), device=device), atol=2.e-6)


def test_rank_reference_excludes_queries_and_other_folds():
    x, _, y = _example(6)
    order = torch.arange(len(y)-10, device=y.device)
    a = _copula(x, order)
    x[-7:] -= 1.
    b = _copula(x, order)
    assert torch.equal(a[:-7], b[:-7])
    ii, jj = order.tensor_split(2)
    x[jj] += 7.
    c = _copula(x, order)
    assert torch.equal(c[ii], a[ii])
