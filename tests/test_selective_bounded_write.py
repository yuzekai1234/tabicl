"""A800: python -m pytest tests/test_selective_bounded_write.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_bounded_write import MODES, _solve, _write
from tabicl._model._anchor_posterior import RowMessage


@pytest.mark.parametrize("scale", [.0001, 1., 1.e5])
def test_independent_exact_solve_and_bound(scale: float) -> None:
    torch.manual_seed(283)
    d, c = 23, 8
    w = torch.randn(d, c)
    w[:, -1] = w[:, 0]
    r = torch.randn(31, c) * scale
    energy = torch.tensor(.298)
    result = _solve(w, r, energy)
    gram = w.double().T @ w.double()
    ridge = .1 * gram.diagonal().mean().clamp_min(1.e-6)
    lam = r.double().square().sum(1) / energy + ridge
    rhs = gram[None] + torch.eye(c, dtype=torch.float64) * lam[:, None, None]
    ref = torch.linalg.solve(rhs, r.double()[:, :, None]).squeeze(-1) @ w.double().T
    torch.testing.assert_close(result, ref.float(), atol=1.e-7, rtol=2.e-5)
    assert (result.norm(dim=1) <= .5 * energy.sqrt() + 2.e-6).all()
    assert _solve(w, r, torch.tensor(0.)).count_nonzero() == 0


@pytest.mark.parametrize("mode", MODES)
def test_independent_extreme_queries(mode: str) -> None:
    torch.manual_seed(2283)
    h = torch.randn(1, 133, 16)
    s = torch.randn(133, 3)
    s[-4:] *= 1.e15
    k = 103
    message = RowMessage(s, k, .5, fold_order=torch.randperm(k))
    y = _write(h, message, mode)
    assert torch.isfinite(y).all()
    rms = (h[0, :k] - h[0, :k].mean(0)).square().sum(1).mean().sqrt()
    assert (y[0, k:].norm(dim=1) <= .25 * rms + 2.e-6).all()
    s[-1] = 0.
    z = _write(h, message, mode)
    torch.testing.assert_close(y[:, :-1], z[:, :-1])
    h.fill_(1.)
    assert _write(h, message, mode).count_nonzero() == 0


def test_high_residual_shrinkage() -> None:
    w = torch.eye(3)
    r = torch.eye(3)
    e = torch.tensor(1.)
    large = _solve(w, r * 1.e6, e)
    assert large.norm() < _solve(w, r, e).norm() * 1.e-4
    with pytest.raises(ValueError):
        _solve(w, r, e, 0.)
