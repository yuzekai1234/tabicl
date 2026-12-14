"""Orthogonal joint-coordinate controls, run in the server environment.

    python -m pytest -q tests/test_rars_graph_lift.py
"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_graph_lift import candidates, decompose
from _rars_unified import EvidenceField, inject


# ---- Independent dense reference including the large square root
def _invroot(c: torch.Tensor) -> torch.Tensor:
    s, v = torch.linalg.eigh(c)
    return (v*s.rsqrt()) @ v.T


@pytest.mark.parametrize("d,b,n,theta", [(16, 5, 32, .25), (9, 4, 5, 0.), (10, 1, 13, .33), (5, 7, 42, 1.)])
def test_joint_coordinates(d: int, b: int, n: int, theta: float) -> None:
    rng = torch.Generator().manual_seed(212)

    def data(k: int, m: int) -> torch.Tensor:
        return torch.randn((k, m), dtype=torch.double, generator=rng)

    x, t, p = data(n, d), data(n, b), data(d, b)
    p[:, -1] = p[:, 0].clone()
    a, h, z = decompose(x, t, p, theta)
    y = x+a+h
    u = theta*p
    torch.testing.assert_close(y, (x+theta*t @ u.T) @ _invroot(torch.eye(d)+u @ u.T))
    torch.testing.assert_close(z, (theta*t-x @ u) @ _invroot(torch.eye(b)+u.T @ u))
    kernel = x @ x.T + theta**2*t @ t.T
    torch.testing.assert_close(y @ y.T + z @ z.T, kernel)
    if b <= d:
        w = torch.linalg.qr(data(d, b)).Q.T
        folded = y+z @ w
        cross = y @ w.T @ z.T
        torch.testing.assert_close(folded @ folded.T, kernel+cross+cross.T)
    a, h, z = decompose(x, x @ p, p, theta)
    torch.testing.assert_close(h, torch.zeros_like(h))
    torch.testing.assert_close(z, torch.zeros_like(z))


# ---- Deployment-like slicing, no labels or cross-query information
@pytest.mark.parametrize("k,b", [(3, 1), (19, 3), (48, 10)])
def test_graph_controls(k: int, b: int) -> None:
    rng = torch.Generator().manual_seed(11)
    hidden = torch.randn(k+9, 32, generator=rng)
    t = torch.randn(k+9, b, generator=rng)
    order = torch.randperm(k, generator=rng)
    field = EvidenceField(t, order, .7)
    got = dict(candidates(hidden, field, 4.))
    mini = dict(candidates(hidden[:k+1], EvidenceField(t[:k+1], order, .7), 4.))
    assert len(got) == 13
    assert all(torch.isfinite(d).all() for d in got.values())
    for name, value in got.items():
        torch.testing.assert_close(value[:k+1], mini[name], rtol=1.e-4, atol=2.e-5)
    same = inject(hidden, field, lam=4.)
    torch.testing.assert_close(got["lift_matched"].norm(dim=1), same.norm(dim=1), rtol=1.e-4, atol=1.e-5)
    torch.testing.assert_close(got["flat"], inject(hidden, field, lam=4., ablate="both"))
    torch.testing.assert_close(got["lift"], got["lift_native"]+got["lift_new"])
    torch.testing.assert_close(got["lift"], got["lift_inverse"]+got["lift_stretch"])
    assert all(d.abs().max() == 0. for _, d in candidates(hidden, EvidenceField(t, order, 0.), 4.))


def test_graph_rank_and_constant() -> None:
    x = torch.ones(9, 16)
    order = torch.arange(7)
    for _, d in candidates(x, EvidenceField(torch.ones(9, 3), order), 8.):
        assert d.abs().max() == 0.
    with pytest.raises(ValueError):
        list(candidates(x, EvidenceField(x, order), 8.))
    with pytest.raises(ValueError):
        decompose(x, x, x, .25)
