"""A800. python -m pytest tests/test_rars_press_gate.py"""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_press_gate import candidates, leave_one_out, strength
from _rars_rei_recipe import update
from _rars_unified import EvidenceField


# ---- Compare analytic predictions to literal deletion, holding regularization fixed
@pytest.mark.parametrize("n,d", [(2, 17), (7, 20), (21, 21), (33, 9)])
@pytest.mark.parametrize("level", [.125, 1., 8.])
def test_analytic_leave_one_out(n: int, d: int, level: float) -> None:
    torch.manual_seed(83)
    x, y = torch.randn(n, d, dtype=torch.float64), torch.randn(n, 4, dtype=torch.float64)
    x, y = x-x.mean(0), y-y.mean(0)
    _, b = leave_one_out(x, y, level)
    penalty = level * x.square().sum()/d
    for i in range(n):
        keep = torch.arange(n) != i
        a, t = x[keep], y[keep]
        u = a-a.mean(0)
        p = torch.linalg.solve(u.T @ u + penalty*torch.eye(d, dtype=u.dtype), u.T @ (t-t.mean(0)))
        literal = (x[i]-a.mean(0)) @ p + t.mean(0)
        torch.testing.assert_close(b[i], literal, atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize("k", [2, 5, 16, 64])
def test_endpoints_and_receivers(k: int) -> None:
    torch.manual_seed(43)
    h, z = torch.randn(k+5, 16), torch.randn(k+5, 6)
    order = torch.randperm(k)
    field = EvidenceField(z, order, .89)
    result = dict(candidates(h, field, 4.))
    assert len(result) == 14
    torch.testing.assert_close(result["baseline"], update(h, field))
    torch.testing.assert_close(result["isometry"], update(h, field, "isometric"))
    altered = z.clone()
    altered[order.tensor_split(2)[1]] += 1.e3
    alternate = dict(candidates(h, EvidenceField(altered, order, .89), 4.))
    z[-1].fill_(76.)
    h[-1].fill_(-101.)
    shifted = dict(candidates(h, field, 4.))
    for name, d in result.items():
        first = order.tensor_split(2)[0]
        torch.testing.assert_close(shifted[name][:-1], d[:-1])
        torch.testing.assert_close(alternate[name][first], d[first])
        assert torch.isfinite(d).all()


def test_null_and_no_signal() -> None:
    t = torch.randn(9, 4)
    for key in ("skill", "slope"):
        assert strength(t, t, key) == 1.
        assert not strength(t, -t, key)
        assert not strength(t*0., t*0., key)
    hidden = torch.randn(9, 16)
    field = EvidenceField(torch.zeros_like(t), torch.arange(6))
    for _, d in candidates(hidden, field, 8.):
        assert not d.count_nonzero()
