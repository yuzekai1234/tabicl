"""Run on A800 using python -m pytest tests/test_rars_pre_kernel.py."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_similarity import Model, scalar
from _rars_pre_kernel import FIELDS, angles, candidates, compact, coordinates, designs, rotate
from _rars_rei_recipe import update
from _rars_unified import EvidenceField


# ---- Rotation identities and Gaussian conditional inner products
def test_bilateral_phase() -> None:
    torch.manual_seed(37)
    u = torch.randn(22, 32)
    phase = torch.randn(1, 16)
    v = rotate(u, phase)
    torch.testing.assert_close(v @ v.T, u @ u.T, atol=1.e-5, rtol=1.e-5)
    x = torch.randn(16, 8)
    t = angles(x, 14, 100000, 311)
    norm = (x[:14]-x[:14].mean(0)).square().sum(1).mean()
    sine, cosine = (t[1]-t[0]).sin().mean(), (t[1]-t[0]).cos().mean()
    expected = torch.exp(-.5*(x[1]-x[0]).square().sum()/norm)
    assert abs(sine) < .017 and abs(cosine-expected) < .017


@pytest.mark.parametrize("m", [2, 8, 33])
def test_support_only_rank_selection(m: int) -> None:
    torch.manual_seed(900)
    k = 45
    h, y = torch.randn(61, 64), torch.randn(61, m)
    order = torch.randperm(k)
    f = EvidenceField(y, order)
    d = update(h, f)
    current, receipt = designs(h, f, d)
    h2, y2, d2 = (torch.cat((t, 100.*torch.randn(4, t.size(1)))) for t in (h, y, d))
    extended, full = designs(h2, EvidenceField(y2, order), d2)
    assert tuple(current) == FIELDS and torch.isfinite(receipt).all()
    torch.testing.assert_close(receipt, full)
    for key, model in current.items():
        assert model.z.size(1) == min(m, 32)
        torch.testing.assert_close(model.z, extended[key].z[:len(h)], atol=3.e-6, rtol=5.e-6)
    assert (receipt[:, 0] <= 1. + 1.e-6).all()
    torch.testing.assert_close(receipt[-1], receipt[-2], rtol=1.e-5, atol=1.e-5)
    written = dict(candidates(h, f, 4.))
    assert len(written) == 14
    for name, value in written.items():
        assert torch.isfinite(value).all()
        if not name.startswith("aux_"):
            torch.testing.assert_close(value.norm(dim=1), d.norm(dim=1))
    for loc, centered, residual, p, radius in coordinates(h, f):
        assert centered.shape == residual.shape == (len(h[loc]), m)


def test_constant_support() -> None:
    h = torch.ones(30, 16)
    m, info = compact(h, 26, 8)
    assert torch.isfinite(info).all()
    assert (m.z == 0.).all() and (m.op == 0.).all()



@pytest.mark.parametrize("width", [5, 14, 300])
def test_matched_wide_bias(width: int) -> None:
    torch.manual_seed(9543)
    q = torch.randn(1, 2, 37, 8)
    key, value = torch.randn(1, 2, 20, 8), torch.randn(1, 2, 20, 8)
    z = torch.randn(37, width)
    design = Model.fit(z, 20)
    slope = design.slope(q, key)
    for sign in (-1., 0., 1.):
        y = scalar(q, key, value, design.z, slope*sign)
        x = scalar(q, key, value, design.z, slope*sign, flexible=True)
        torch.testing.assert_close(x, y)
