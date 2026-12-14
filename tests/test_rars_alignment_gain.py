"""A800 verification of the alignment optimizer before development evaluation.

    python -m pytest -q tests/test_rars_alignment_gain.py
"""

from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import polynomial as poly
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_alignment_gain import COLUMNS, FIXED, TUNED, candidates, maximize, polynomials
from _rars_unified import EvidenceField


# ---- Check available inner products against actual projected N by N kernels on small synthetic data
def _gram(x: torch.Tensor, hollow: bool) -> torch.Tensor:
    n = len(x)
    x = x.double()-x.double().mean(0)
    m = x @ x.T
    if not hollow:
        return m
    m.fill_diagonal_(0.)
    s = m.sum(1)
    out = m - (s[:, None]+s[None])/(n-2) + s.sum()/((n-1)*(n-2))
    out.fill_diagonal_(0.)
    torch.testing.assert_close(out.sum(1), torch.zeros_like(s), rtol=0., atol=1.e-10)
    return out


@pytest.mark.parametrize("n", [4, 23, 77])
@pytest.mark.parametrize("hollow", [False, True])
def test_kernel_polynomial(n: int, hollow: bool) -> None:
    gen = torch.Generator().manual_seed(41)
    x, d = torch.randn(2, n, 8, generator=gen, dtype=torch.float64)
    y = torch.randn(n, 4, generator=gen, dtype=torch.float64)
    p, q, r = (z.numpy() for z in polynomials(x, d, y, hollow))
    for a in (-1., 0., 1., 1.55):
        target = _gram(y, hollow)
        cand = _gram(x + a*d, hollow)
        np.testing.assert_allclose(poly.polyval(a, p), (target*cand).sum().item(), rtol=1.e-10)
        np.testing.assert_allclose(poly.polyval(a, q), cand.square().sum().item(), rtol=1.e-10)
        np.testing.assert_allclose(r, target.square().sum().item(), rtol=1.e-10)
    for upper in (1., 2.):
        t, low, joint, end, best = maximize(p, q, float(r), upper)
        z = np.linspace(0., upper, 10001)
        grid = poly.polyval(z, p)/np.sqrt(poly.polyval(z, q)*r)
        assert best >= grid.max()-1.e-9 and 0. <= t <= upper
        np.testing.assert_allclose([low, joint, end], grid[[0, int(10000/upper), -1]])


def test_interior_and_fallback() -> None:
    rng = torch.Generator().manual_seed(47)
    x, d = torch.randn(2, 46, 8, generator=rng, dtype=torch.float64)
    p, q, r = (a.numpy() for a in polynomials(x, d, x+.815*d))
    t, *_, best = maximize(p, q, float(r), 2.)
    assert abs(t-.815) < 1.e-8 and abs(best-1.) < 1.e-9
    assert maximize(p*0., q, 0., 2.)[0] == 1.
    assert maximize(p*0., q, 1., 2.)[0] == 1.
    with pytest.raises(ValueError):
        polynomials(x[:3], d[:3], x[:3])


def test_reference_separation() -> None:
    rng = torch.Generator().manual_seed(491)
    h = torch.randn(36, 64, generator=rng)
    t = torch.randn(36, 9, generator=rng)
    order = torch.randperm(25, generator=rng)
    a, b = order.tensor_split(2)
    field = EvidenceField(t, order)
    refs = [t[b], t[a], t[order]]
    y = torch.randn(25, 3, generator=rng)
    trace = []
    values = dict(candidates(h, field, y, refs, 4., trace))
    assert set(values) == set(FIXED+TUNED)
    assert trace[0].shape == (3, len(TUNED), len(COLUMNS))
    # An unrelated query and a received label should not alter this receiver's transformation.
    alt, changed = h.clone(), y.clone()
    alt[-1] *= 5.
    changed[a] = 0.
    after = []
    check = dict(candidates(alt, field, changed, refs, 4., after))
    assert torch.equal(trace[0][0], after[0][0])
    for key in values:
        assert torch.equal(values[key][a], check[key][a])
    fixed = []
    others = dict(candidates(alt, field, y, refs, 4., fixed))
    assert torch.equal(trace[0], fixed[0])
    for key in values:
        assert torch.equal(values[key][:-1], others[key][:-1])
