"""Tests on A800. PYTHONPATH=src:.:scripts python -m pytest tests/test_rars_unified.py"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_frame_write import walsh
from _rars_unified import EvidenceField, _inverse, _ridge, class_field, correction, inject, scalar_field


@pytest.mark.parametrize("m", [1, 6, 45])
@pytest.mark.parametrize("scale", [1., 4., 16.])
def test_augmented_minimum_energy(m: int, scale: float) -> None:
    torch.manual_seed(204)
    a = torch.randn(32, m, dtype=torch.float64)
    t = torch.randn(23, m, dtype=torch.float64)
    w = walsh(m, 32, a.device, 5119).double()
    u, v = correction(a, t, scale)
    torch.testing.assert_close(u @ a + scale**.5 * v, t)
    # Orthogonality to any feasible perturbation is the first-order optimality condition.
    dx = torch.randn_like(u)
    dv = -(dx @ a) / scale**.5
    assert float(((dx*u).sum() + (dv*v).sum()).abs()) < 1.e-8
    assert (u + dx).square().sum() + (v + dv).square().sum() > u.square().sum() + v.square().sum()
    torch.testing.assert_close(t @ _inverse(a, w, scale), u + v @ w)


@pytest.mark.parametrize("n", [5, 32, 52])
def test_read_map_exact_ridge(n: int) -> None:
    torch.manual_seed(n)
    x = torch.randn(n, 32, dtype=torch.float64)
    y = torch.randn(n, 7, dtype=torch.float64)
    gram = x.T @ x
    lam = gram.trace() / x.shape[1]
    expected = torch.linalg.solve(gram + lam * torch.eye(32, dtype=torch.float64), x.T @ y)
    torch.testing.assert_close(_ridge(x, y), expected)


@pytest.mark.parametrize("m", [1, 7])
def test_alignment_and_query_independence(m: int) -> None:
    torch.manual_seed(271)
    k = 50
    order = torch.randperm(k)
    h = torch.randn(70, 32)
    t = torch.randn(70, m)
    field = EvidenceField(t, order)
    old = h.clone()
    full = inject(h, field)
    assert torch.equal(old, h)
    narrow = inject(h[:53], EvidenceField(t[:53], order))
    torch.testing.assert_close(full[:53], narrow, atol=1.e-5, rtol=1.e-5)
    other = t.clone()
    left, right = order.tensor_split(2)
    other[right] *= 73.
    other[k:] += 100.
    assert torch.equal(full[left], inject(h, EvidenceField(other, order))[left])
    # Independently reordering supports (with associated fold indices) and query rows preserves semantics.
    perm = torch.cat((torch.randperm(k), k + torch.randperm(len(t) - k)))
    reordered = EvidenceField(t[perm], perm.argsort()[order])
    torch.testing.assert_close(full[perm], inject(h[perm], reordered), atol=1.e-5, rtol=1.e-5)
    torch.testing.assert_close(full, inject(h, field, ablate="native") + inject(h, field, ablate="new"),
                               atol=1.e-5, rtol=1.e-5)
    torch.testing.assert_close(3. * full, inject(3. * h, field), atol=1.e-5, rtol=1.e-5)


def test_zero_and_duplicate_inputs() -> None:
    order = torch.randperm(18)
    h = torch.ones(37, 32)
    z = torch.ones(37)
    assert not inject(h, scalar_field(z, order, 1.)).any()
    z[18:] += 1.
    field = scalar_field(z, order, 1.)
    assert not inject(h, field, ablate="new").any()
    assert inject(h, field)[18:].norm() > 0.
    assert not inject(h, scalar_field(z, order, 0.)).any()
    with pytest.raises(ValueError):
        inject(h, field, lam=0.)


def test_class_adapter_preserves_class_shift_norm() -> None:
    torch.manual_seed(33)
    n, k, c = 60, 40, 6
    y, order = torch.randint(c, (k,)), torch.randperm(k)
    p = torch.randn(n, c).softmax(1)
    parts = torch.randn(n, c, 5)
    field = class_field(parts, p, y, order)
    s = field.scores
    pi = torch.nn.functional.one_hot(y, c).float().mean(0)
    for fold in order.tensor_split(2):
        torch.testing.assert_close(s[fold].norm(), (p[fold] - pi).norm())
    offsets = torch.randn(n, 1, 5)
    torch.testing.assert_close(s, class_field(parts + offsets, p, y, order).scores, atol=1.e-6, rtol=1.e-5)
    assert s.shape == (n, 30)
