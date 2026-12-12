"""Check the frozen decoder differential, inverse, and row independence."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from _selective_tangent import decode, jacobian, move


def _head(pre: bool) -> SimpleNamespace:
    return SimpleNamespace(
        max_classes=10, norm_first=pre, ln=nn.LayerNorm(16),
        decoder=nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 10)),
    )


@pytest.mark.parametrize("pre", [False, True])
def test_centered_differential(pre: bool) -> None:
    model = _head(pre)
    h = torch.randn(5, 16, requires_grad=True)
    with torch.no_grad():
        model.ln.weight.copy_(torch.rand_like(model.ln.weight))
    out = model.decoder(model.ln(h) if pre else h)[:, :4] / .85
    torch.testing.assert_close(decode(model, h, 4, .85), out)
    z = out - out.mean(1, keepdim=True)
    expected = torch.stack([torch.autograd.grad(part.sum(), h, retain_graph=True)[0] for part in z.T], 1)
    torch.testing.assert_close(jacobian(model, h, 4, .85), expected, atol=2e-6, rtol=2e-5)


def test_inverse_displacement_and_bound() -> None:
    torch.manual_seed(1234)
    model = _head(True)
    h = torch.randn(29, 16)
    delta = torch.randn(29, 3) * .001
    y = move(model, h, delta, .9, 1., .01, .1)
    assert move(model, h, delta, .9, 0., .01, .1) is h
    actual = decode(model, y, 3, .9) - decode(model, h, 3, .9)
    err = actual - actual.mean(1, keepdim=True) - delta + delta.mean(1, keepdim=True)
    assert err.norm() < .25 * delta.norm()
    torch.testing.assert_close(y[:1], move(model, h[:1], delta[:1], .9, 1., .01, .1))
    huge = move(model, h, delta * 1e5, .9, 1., .1, .12)
    assert ((huge - h).norm(dim=1) <= .121 * h.norm(dim=1)).all()
    with pytest.raises(ValueError):
        move(model, h, delta[:-1], .9, 1., .01, .1)
