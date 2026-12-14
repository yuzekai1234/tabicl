"""A800. Regression local-risk and weighted assignment likelihood checks."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_matched import _rank_grad, calibrate, exchange_design, settings
from _rars_rei_recipe import calibrate as locked
from study_rars_uncertainty import _pool


# ---- Explicit gradient and information matrix
@pytest.mark.parametrize("mode", ["natural", "within", "cross", "equal"])
def test_retrospective(mode: str) -> None:
    torch.manual_seed(13)
    x = torch.randn(57, 3, 5, dtype=torch.float64)
    y, w = torch.arange(len(x)) % 3, torch.ones(len(x), dtype=x.dtype)
    z, mass = exchange_design(x, y, w, 23, mode)
    shifted = x + torch.randn(3, 5)
    u, weight = exchange_design(shifted, y, w, 23, mode)
    torch.testing.assert_close(z, u)
    torch.testing.assert_close(weight, mass)
    torch.testing.assert_close(mass.sum(), x.new_tensor(len(x)/2))
    b = torch.randn(5, dtype=x.dtype)
    g, h = _rank_grad(z, mass, b)

    def loss(v: torch.Tensor) -> torch.Tensor:
        return mass @ F.softplus(-(z @ v))

    torch.testing.assert_close(g, torch.autograd.functional.jacobian(loss, b))
    torch.testing.assert_close(h, torch.autograd.functional.hessian(loss, b))


def test_held_out_label_invariance() -> None:
    torch.manual_seed(44)
    k, m, q, c = 23, 73, 13, 3
    y, u = torch.arange(k) % c, torch.arange(m) % c
    a = [[torch.randn(rows, c, width) for width in (3, 5, 8, 1, 2)] for rows in [k+q, m, q]]
    order = torch.randperm(k)
    ref = locked(y, u, order, a)
    current = calibrate(y, u, order, a, settings()["check"])
    assert torch.equal(ref.parts, current.parts) and torch.equal(ref.logits, current.logits)
    for name in ("pair", "equal", "impact_pair", "balanced"):
        cfg = settings()[name]
        held = order.tensor_split(2)[0]
        alt = y.clone()
        alt[held] = (y[held]+1) % c
        ex = calibrate(y, u, order, a, cfg)
        perturbed = calibrate(alt, u, order, a, cfg)
        assert torch.equal(ex.logits[held], perturbed.logits[held])
        assert torch.equal(ex.parts[held], perturbed.parts[held])


def test_local_risk_pools_ties_without_query_feedback() -> None:
    y = np.arange(48.)**2
    z = np.r_[np.zeros(48), 5., -4., .5]
    np.testing.assert_allclose(_pool(z, y), np.full(3, y.mean()))
    z = np.r_[np.arange(48.)//3, 5., -4., .5]
    a = _pool(z, y)
    np.testing.assert_array_equal(a, _pool(np.r_[z, 6., 1.e8], y)[:3])
