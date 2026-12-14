"""A800: python -m pytest tests/test_selective_rotation.py."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_rotation import RULES, Rotation, _turn
from _selective_shallow_flops import ReaderMeter
from _selective_signal import _strength


# ---- Compare with an explicit small dense row rotation only in this test.
def _fixture(c: int = 4) -> tuple:
    rng = torch.Generator().manual_seed(7183)
    h = torch.randn(53, 21, generator=rng)
    z = torch.randn(53, c, generator=rng)
    order = torch.randperm(47, generator=rng)
    return h, z, order


@pytest.mark.parametrize("c", [2, 4, 10])
def test_cayley_full_matrix_and_direction(c):
    h, z, _ = _fixture(c)
    x = h.double() - h.double().mean(0)
    a = z.double() - z.double().mean(0)
    a = a / a.norm()
    b = x @ (x.T @ a)
    b = b / b.norm()
    omega = a @ b.T - b @ a.T
    half = .25 * _strength(z).double().sqrt() * omega
    eye = torch.eye(len(x), dtype=torch.float64)
    transform = torch.linalg.solve(eye - half, eye + half)
    d = Rotation.fit(h, z).apply(h, z).double()
    neg = Rotation.fit(h, z, "reverse").apply(h, z).double()
    torch.testing.assert_close(x + d, transform @ x, atol=2.e-6, rtol=1.e-5)
    torch.testing.assert_close(x + neg, transform.T @ x, atol=2.e-6, rtol=1.e-5)
    assert (a.T @ (x + d)).norm() > (a.T @ x).norm() > (a.T @ (x + neg)).norm()


@pytest.mark.parametrize("rule", RULES)
def test_folds_and_batch_independence(rule):
    h, z, order = _fixture()
    meter = ReaderMeter()
    out = _turn(h[None], z, order, rule, meter)[0]
    bill = meter.report()
    assert bill["stages"]["write"]["matmul"] > 0
    assert bill["stages"]["project"]["matmul"] == 6 * 6 * 21 * 4
    first, second = order.tensor_split(2)
    if rule not in ("tangent", "oblique"):
        for ids in (first, second):
            x = h[ids].double()
            y = x + out[ids].double()
            torch.testing.assert_close(y.mean(0), x.mean(0), atol=2.e-6, rtol=1.e-5)
            torch.testing.assert_close(y.T @ y, x.T @ x, atol=3.e-5, rtol=1.e-5)
    other = z.clone()
    other[first] *= -1.
    changed = _turn(h[None], other, order, rule, ReaderMeter())[0]
    torch.testing.assert_close(out[second], changed[second], rtol=0., atol=0.)
    proj = Rotation.fit(h[:47], z[:47], rule)
    separate = torch.stack([proj.apply(a[None], b[None])[0] for a, b in zip(h[47:], z[47:])])
    torch.testing.assert_close(separate, out[47:])
    permuted = Rotation.fit(h[order], z[order], rule).apply(h[47:], z[47:])
    torch.testing.assert_close(permuted, out[47:], atol=2.e-5, rtol=1.e-4)


def test_zero_information_and_constraints():
    h, z, order = _fixture()
    for rule in RULES:
        for x, v in [(h, z[:1].expand_as(z)), (h[:1].expand_as(h), z), (h[:1], z[:1])]:
            d = Rotation.fit(x, v, rule).apply(x, v)
            assert (d == 0.).all()
    with pytest.raises(ValueError):
        Rotation.fit(h, z, "missing")
    with pytest.raises(ValueError):
        _turn(h[None], z, order[:1], "turn", ReaderMeter())
