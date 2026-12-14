"""A800 checks for the nonlinear evidence calibration in both tasks."""

import pytest
import torch

from _rars_evidence_transform import regularize
from _rars_local_calibration import MODES, categorical, continuous, features, solve
from _rars_value_fit import Readout, pooled
from study_rars_local_calibration import corrections


# ---- Compare the batched information matrices with explicit coordinate-wise formulas
@pytest.mark.parametrize("mode", ("joint", "fixed", "detail"))
def test_reference_equations(mode: str) -> None:
    rng = torch.Generator().manual_seed(72)
    x = torch.randn(23, 8, dtype=torch.float64, generator=rng)
    e = torch.randn(19, 5, dtype=torch.float64, generator=rng)*2.
    v = torch.rand(19, 5, dtype=torch.float64, generator=rng)
    w = torch.arange(1, 20, dtype=torch.float64)
    a, q = x[:19], x[19:]
    got, record = solve(x, e, v, w, mode)
    w = w/w.mean()
    g = (w[:, None]*e).T@a
    mass = torch.stack([a.T@torch.diag(w*u)@a for u in v.T])
    b = (w.square()*v.sum(1)*a.square().sum(1)).sum()
    s = 1. if mode == "fixed" else float(((g.square().sum()-b)/mass.square().sum()).clamp(0., 1.))
    expected = torch.stack([q@torch.linalg.solve(torch.eye(8)+s*m, s*t) for m, t in zip(mass, g)], 1)
    assert record["share"] == pytest.approx(s)
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("mode", MODES[1:])
def test_recipients_do_not_set_scaling(mode: str) -> None:
    rng = torch.Generator().manual_seed(795)
    a = torch.randn(93, 3, generator=rng)
    b = torch.randn(93, 30, generator=rng)
    x = features(a, b, 76, mode)
    a[86:] *= -12.
    b[86:] += 5.
    y = features(a, b, 76, mode)
    torch.testing.assert_close(x[:86], y[:86])
    assert x.size(1) == 64


def test_identical_readings_or_no_residual() -> None:
    a = torch.ones(100, 4, dtype=torch.float64)
    y = a[:, 0]
    for mode in MODES[1:]:
        got, note = continuous(a, y, torch.ones(4, dtype=torch.float64)/4, a[:4]*100., mode)
        assert not got.any() and note["norm"] == 0


def test_shared_correction_keeps_contrasts_and_class_order() -> None:
    rng = torch.Generator().manual_seed(34)
    p = torch.tensor([2, 0, 1])
    parts = torch.randn(21, 3, 5, generator=rng)
    z = parts.sum(2)
    labels = z[:15].argmax(1)
    a = Readout(z[:15], parts[:15])
    b = Readout(z[15:], parts[15:])
    y, _ = categorical(a, labels, torch.ones(15), b, "fixed")
    assert (y.logits-b.logits).norm() > 0
    torch.testing.assert_close(y.logits-b.logits, (y.parts-b.parts).sum(2))
    a = Readout(z[:15, p], parts[:15, p])
    b = Readout(z[15:, p], parts[15:, p])
    r, _ = categorical(a, p.argsort()[labels], torch.ones(15), b, "fixed")
    torch.testing.assert_close(y.logits[:, p], r.logits, atol=2e-5, rtol=2e-5)


def test_real_response_equivariance() -> None:
    rng = torch.Generator().manual_seed(351)
    f = torch.randn(101, 6, dtype=torch.float64, generator=rng)
    y = f[:, 0].square()
    q = f[:3]*2
    w = f.new_ones(6)/6
    a, _ = continuous(f, y, w, q, "joint")
    b, _ = continuous(11.-2*f, 11.-2*y, w, 11.-2*q, "joint")
    torch.testing.assert_close(-2*a, b)


def test_class_correction_receivers_are_disjoint() -> None:
    rng = torch.Generator().manual_seed(10)
    raw = [[torch.randn(n, 3, 2, generator=rng) for _ in range(5)] for n in (31, 66, 7)]
    y, u = torch.arange(24)%3, torch.arange(66)%3
    order = torch.randperm(24, generator=rng)

    def run(target: torch.Tensor) -> dict:
        old = pooled(target, u, order, *[regularize(v, "base_root") for v in raw])
        return corrections(target, u, order, raw, old)[0]

    base = run(y)
    y[order[:12]] = (y[order[:12]]+1)%3
    changed = run(y)
    for mode in MODES:
        torch.testing.assert_close(base[mode].parts[order[:12]], changed[mode].parts[order[:12]], rtol=0, atol=0)
