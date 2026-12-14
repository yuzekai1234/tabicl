"""A800 checks of the first pre-norm GELU response on synthetic row vectors."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_ffmap import Response, candidates
from _rars_rei_recipe import update
from _rars_unified import EvidenceField


# ---- The local map excludes attention, excludes labels and never fits weights
def _block() -> nn.Module:
    block = nn.TransformerEncoderLayer(64, 4, dim_feedforward=128, activation="gelu", norm_first=True)
    block.eval().requires_grad_(False)
    block.norm2.weight.copy_(torch.linspace(.3, 1.4, 64))
    return block


def test_frozen_tangent() -> None:
    torch.manual_seed(341)
    layer = _block()
    h, delta, other = torch.randn(3, 27, 64)
    clean = h.clone()
    response = Response(layer, h)
    torch.testing.assert_close(response.hidden, layer._ff_block(layer.norm2(h)))
    jvp = response.apply(delta)
    vjp = response.adjoint(other)
    torch.testing.assert_close((other*jvp).sum(1), (delta*vjp).sum(1), rtol=2.e-5, atol=2.e-5)
    eps = .002
    plus = layer._ff_block(layer.norm2(h+delta*eps))
    minus = layer._ff_block(layer.norm2(h-delta*eps))
    torch.testing.assert_close(jvp, (plus-minus)/(2.*eps), rtol=.001, atol=1.2e-4)
    assert torch.equal(clean, h)


@pytest.mark.parametrize("m", [1, 10, 33])
def test_local_response_order_and_scope(m: int) -> None:
    torch.manual_seed(2026)
    predictor = SimpleNamespace(tf_icl=SimpleNamespace(blocks=[_block()]))
    h = torch.randn(65, 64)
    z = torch.randn(65, m)
    order = torch.randperm(39)
    field = EvidenceField(z, order, .75)
    maps = dict(candidates(predictor, h, field, 4., "response"))
    assert len(maps) == 15 and torch.equal(maps["old"], update(h, field))
    h[57:] += 3.*torch.randn_like(h[57:])
    z[57:] /= 8.
    alt = dict(candidates(predictor, h, field, 4., "response"))
    for key, d in maps.items():
        assert torch.isfinite(d).all()
        torch.testing.assert_close(alt[key][:57], d[:57], rtol=1.e-5, atol=1.e-5)
        if key.endswith(("_plus", "_minus")):
            for part in order.tensor_split(2):
                torch.testing.assert_close(d[part].norm(), maps["old"][part].norm())
    assert not torch.equal(maps["old"][57:], alt["old"][57:])
