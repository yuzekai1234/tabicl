"""Operator variance controls. Run only on the A800 with the project environment.

    python -m pytest -q tests/test_rars_operator_variance.py
"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_operator_variance import candidates, cautious_inverse, deletion, stable_map
from _rars_press_gate import candidates as scalar
from _rars_unified import EvidenceField, _inverse


# ---- Remove every row, refit the intercept, and compare both covariance contractions
@pytest.mark.parametrize("n,d", [(3, 7), (10, 14), (13, 13), (38, 9)])
def test_rars_delete_one_contractions(n: int, d: int) -> None:
    rng = torch.Generator().manual_seed(51)
    x = torch.randn(n, d, generator=rng, dtype=torch.double)
    t = torch.randn(n, 6, generator=rng, dtype=torch.double)
    x, t = x-x.mean(0), t-t.mean(0)
    full, deleted, c, b = deletion(x, t)
    ridge = torch.eye(d, dtype=x.dtype)*x.square().sum()/d
    torch.testing.assert_close(full, torch.linalg.solve(x.T @ x + ridge, x.T @ t))
    maps = []
    for i in range(n):
        keep = torch.arange(n) != i
        u, z = x[keep], t[keep]
        xx, yy = u-u.mean(0), z-z.mean(0)
        a = torch.linalg.solve(xx.T @ xx + ridge, xx.T @ yy)
        torch.testing.assert_close(deleted[i], (x[i]-u.mean(0)) @ a + z.mean(0))
        maps.append(a)
    residual = torch.stack(maps)
    residual -= residual.mean(dim=0)
    torch.testing.assert_close(c, (n-1.)/n * (residual @ residual.mT).sum(0))
    torch.testing.assert_close(b, (n-1.)/n * (residual.mT @ residual).sum(0))
    torch.testing.assert_close(torch.trace(c), torch.trace(b))


# ---- Independent block-system check of the robust augmented right inverse
@pytest.mark.parametrize("lam", [4., 8.])
def test_rars_cautious_inverse(lam: float) -> None:
    rng = torch.Generator().manual_seed(42)
    p, frame = torch.randn(2, 8, 4, generator=rng, dtype=torch.double)
    frame = frame.T
    v = torch.randn(8, 10, generator=rng, dtype=torch.double)
    c = v @ v.T
    eye = torch.eye(8, dtype=p.dtype)
    direct = torch.linalg.solve(p @ p.T + lam*eye + c, p).T
    aux = (torch.eye(4, dtype=p.dtype) - direct @ p)/lam**.5
    torch.testing.assert_close(cautious_inverse(p, c, frame, lam), direct + aux @ frame)
    torch.testing.assert_close(cautious_inverse(p, 0.*c, frame, lam), _inverse(p, frame, lam))


@pytest.mark.parametrize("low_rank", [False, True])
def test_rars_coupled_equation(low_rank: bool) -> None:
    rng = torch.Generator().manual_seed(31)
    p = torch.randn(12, 7, generator=rng, dtype=torch.double)
    z = torch.randn(18, 7, generator=rng, dtype=torch.double)
    if low_rank:
        p[:, -2:], z[:, -2:] = 0., 0.
    h, b = p.T @ p, z.T @ z
    g = stable_map(p, b)
    torch.testing.assert_close((h+b) @ g + g @ (h+b), 2.*h)
    torch.testing.assert_close(g, g.T)
    vals = torch.linalg.eigvalsh(g)
    assert vals.min() > -1.e-10 and vals.max() <= 1.+1.e-10
    rotation = torch.linalg.qr(torch.randn(7, 7, generator=rng, dtype=p.dtype)).Q
    other = stable_map(p @ rotation, rotation.T @ b @ rotation)
    torch.testing.assert_close(other, rotation.T @ g @ rotation)


# ---- No hidden data-dependent parameter can use a query as part of a reference
@pytest.mark.parametrize("k", [2, 9, 40])
def test_rars_operator_visibility(k: int) -> None:
    rng = torch.Generator().manual_seed(514)
    h = torch.randn(k+4, 16, generator=rng)
    t = torch.randn(len(h), 5, generator=rng)
    field = EvidenceField(t, torch.randperm(k, generator=rng), .75)
    old = dict(scalar(h, field, 4.))
    arms = dict(candidates(h, field, 4.))
    assert len(arms) == 18
    for key in ("skill", "skill_residual"):
        torch.testing.assert_close(arms[key], old[key], rtol=1.e-6, atol=1.e-6)
    h[-1] *= 31.
    t[-1] += 71.
    for key, value in candidates(h, field, 4.):
        torch.testing.assert_close(value[:-1], arms[key][:-1])
        assert torch.isfinite(value).all()
    zero = EvidenceField(torch.ones_like(t), field.order, .75)
    for _, value in candidates(h, zero, 4.):
        assert not value.any()
