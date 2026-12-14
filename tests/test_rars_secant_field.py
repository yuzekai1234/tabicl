"""A800. python -m pytest tests/test_rars_secant_field.py"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_links import _fourier
from _rars_secant_field import CLASS_ARMS, REAL_ARMS, categorical, continuous, match, real_parts, secant, simplex
from _rars_unified import EvidenceField


# ---- Exact finite differences under varying offsets and nearly equal values
@pytest.mark.parametrize("scale", [0., 1.e-8, 1., 50.])
def test_probability_conservation(scale: float) -> None:
    torch.manual_seed(5)
    z = torch.randn(19, 8, dtype=torch.float64)
    parts = torch.randn(19, 8, 6, dtype=z.dtype)*scale
    base = z-parts.sum(2)
    log, delta, root = simplex(z, parts)
    p, p0 = z.softmax(1), base.softmax(1)
    torch.testing.assert_close(delta.sum(2), p-p0, atol=5.e-10, rtol=1.e-8)
    torch.testing.assert_close(root.sum(2), 2.*(p.sqrt()-p0.sqrt()), atol=5.e-10, rtol=1.e-8)
    other = simplex(z-3., parts+torch.randn(19, 1, 6, dtype=z.dtype))
    for left, right in zip((log, delta, root), other, strict=True):
        torch.testing.assert_close(left, right, atol=1.e-9, rtol=1.e-7)
        assert torch.isfinite(left).all()


def test_real_conservation() -> None:
    torch.manual_seed(9)
    basis, weight = torch.randn(40, 22), torch.randn(3, 22).softmax(1)
    order = torch.randperm(25)
    z = torch.empty(40)
    for idx, w in zip((*order.tensor_split(2), slice(25, None)), weight, strict=True):
        z[idx] = basis[idx] @ w
    for x in real_parts(z, basis, weight, order):
        torch.testing.assert_close(x.sum(1), z)
        result = x[:, None]*secant(z)[:, :, None]
        torch.testing.assert_close(result.sum(2)[:, 1:], .5*(_fourier(z, 8)-_fourier(z*0., 8)))
    assert secant(torch.zeros(3)).isfinite().all()


def test_reference_energy() -> None:
    torch.manual_seed(14)
    field = EvidenceField(torch.randn(33, 8), torch.randperm(20))
    data = torch.randn(33, 5, 3)
    before = match(data, field)
    for g in field.order.tensor_split(2):
        def size(x: torch.Tensor) -> torch.Tensor:
            return (x[g]-x[g].mean(0)).norm()
        torch.testing.assert_close(size(before), size(field.scores))
    data[-1] += 1.e5
    torch.testing.assert_close(match(data, field)[:-1], before[:-1])


def test_variants() -> None:
    torch.manual_seed(79)
    field = EvidenceField(torch.randn(30, 6), torch.randperm(18))
    h = torch.randn(30, 64)
    discrete = dict(categorical(h, field, torch.randn(30, 3), torch.randn(30, 3, 2)))
    real = dict(continuous(h, field, torch.randn(30, 3), torch.randn(3, 3).softmax(1)))
    assert tuple(discrete) == CLASS_ARMS and tuple(real) == REAL_ARMS
    assert all(d.isfinite().all() and d.shape == h.shape for d in [*discrete.values(), *real.values()])
