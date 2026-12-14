"""Run on A800. Check the shared local estimator and its two adapters."""

from collections import Counter

import pytest
import torch
import torch.nn.functional as F

from _rars_neighborhood import CAP, _continuous, _discrete, blocks, extend, extract, nearby
from _rars_reg_kernels import _metrics
from _rars_value_read import _center, _distance, _map, _regression


# ---- Geometric invariants and an independent dense solve
@pytest.mark.parametrize("mode", ["add", "flat", "smooth"])
def test_equivalent_prediction_and_invariance(mode: str) -> None:
    gen = torch.Generator().manual_seed(122)
    x, q, y = [torch.randn(n, 4, generator=gen, dtype=torch.float64) for n in [42, 7, 42]]
    val = nearby(x, y, q, mode)
    torch.testing.assert_close(nearby(3*x+1., y, 3*q[:1]+1., mode), val[:1])
    torch.testing.assert_close(nearby(x.flip(0), y.flip(0), q, mode), val)
    torch.testing.assert_close(nearby(x, y+2., q, mode), val+2.)
    r = torch.cdist(q, x).square()
    h = r.amax(1, keepdim=True)
    if mode == "smooth":
        truth = (-4*r/h).softmax(1) @ y
    else:
        gram = torch.cdist(x, x).square()
        eye = torch.eye(len(x), dtype=x.dtype)
        rows = []
        for d, scale in zip(r, h, strict=True):
            coef = torch.linalg.solve((-gram/scale).exp()+.01*eye, y-y.mean(0))
            rows.append(y.mean(0)+(-d/scale).exp() @ coef)
        truth = torch.stack(rows)
    torch.testing.assert_close(truth, val)


def test_repeated_locations_and_absent_classes() -> None:
    x = torch.zeros(8, 3)
    t = F.one_hot(torch.arange(8)%2, 3).float()
    out = nearby(x, t, x[2:5], "add")
    torch.testing.assert_close(out, t.double().mean(0).expand_as(out))
    torch.testing.assert_close(out.sum(1), torch.ones(len(out), dtype=out.dtype))


def test_disjoint_receivers_and_capped_buffers() -> None:
    x = torch.randn(3*CAP+95, 3)
    q = torch.cat((x[::200], torch.randn(20, 3)))
    groups = blocks(x, q)
    assert max(len(a) for a, _ in groups) <= CAP
    torch.testing.assert_close(torch.cat([idx for _, idx in groups]).sort().values, torch.arange(len(q)))
    assert len(torch.unique(torch.cat([idx for idx, _ in groups]))) == len(x)
    t = torch.randn(len(x), 1)
    torch.testing.assert_close(nearby(x, t, q, "add")[:6], nearby(x, t, q[:6], "add"))
    assert torch.isfinite(nearby(x*0., t, q, "add")).all()


def test_matched_metric() -> None:
    x, q = torch.randn(47, 3), torch.randn(9, 3)
    y = torch.arange(len(x))%4
    a, b, metric, mean = _discrete(x, y, q, 4)
    gen = torch.Generator().manual_seed(815)
    ids = torch.randperm(len(a), generator=gen)
    z = _map(a[ids], metric)
    gram = (-_distance(z, z).sqrt()).exp()
    gram.fill_diagonal_(1.05)
    coeff = torch.linalg.solve(gram, F.one_hot(y[ids], 4).float()-mean)
    pred = (-_distance(_map(b, metric), z).sqrt()).exp() @ coeff+mean
    torch.testing.assert_close(_center(pred), _regression(x, y, q, 4)[..., 6])
    _, _, t = _continuous(x, y.float(), q, 45, Counter())
    torch.testing.assert_close(t, _metrics(x.double(), y.double(), 45, Counter())[0][-1])


def test_extend_dimensions_and_centering() -> None:
    bills = {}
    out = extract(torch.randn(50, 4), torch.arange(50)%2, torch.randn(5, 4), 3, 23, bills)
    t = torch.randn(5, 3, 9)
    assert bills["add"]["matmul"] > 0 and bills["add"]["solve"] > 0
    for mode in ("add", "smooth", "flat"):
        val = extend(t, out, mode, 6, 3)
        assert val.shape == (5, 3, 12)
        torch.testing.assert_close(val[..., :9], t)
        torch.testing.assert_close(val[..., 9:].mean(1), torch.zeros(5, 3))
    torch.testing.assert_close(extend(t, out, "replace", 6, 3)[..., 6:], out["add"])
    torch.testing.assert_close(extend(t, out, "duplicate", 6, 3)[..., 9:], t[..., 6:])
    z = torch.randn(5, 9)
    y = extend(z, {"add": out["add"][:, 0, 0]}, "replace", 4, 1)
    torch.testing.assert_close(y[:, 4], out["add"][:, 0, 0])
    torch.testing.assert_close(y[:, 5:], z[:, 5:])
    with pytest.raises(ValueError):
        extend(z, out, "replace", 9, 1)
