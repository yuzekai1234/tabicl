"""Controlled attention tests. Run on the A800 with PYTHONPATH=src:.:scripts."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_routes import ARMS, DIRECT, intervene, sample
from report_rars_routes import _effects
from tabicl._model import attention
from tabicl._model.learning import ICLearning


def _problem(depth: int = 1) -> tuple:
    torch.manual_seed(9012)
    model = ICLearning(3, 3, 16, depth, 2, 24, zero_init=False).eval()
    off = torch.randn(1, 11, 16)
    on = off + .45 * torch.randn_like(off)
    return model, off, on, torch.randn(6, 2)


def test_sampling_without_replacement() -> None:
    for k, q in ((1, 1), (17, 3), (100001, 712)):
        ids = sample(k, k + q, torch.device("cpu"))
        assert (ids < k).sum() == min(k, 32)
        assert (ids >= k).sum() == min(q, 64)
        assert ids.min() >= 0 and ids.max() < k + q
        assert (ids[1:] > ids[:-1]).all()


def test_zero_displacement_and_scope() -> None:
    model, off, _, moments = _problem(3)
    native = attention.bounded_sdpa
    result, diag = intervene(model, off, off, 6, moments, lambda x: x)
    assert native is attention.bounded_sdpa
    for arm in ARMS:
        assert torch.equal(result[arm], result["off"])
    for key, v in diag.items():
        if key not in ("base_mass", "ids"):
            assert v.abs().max() == 0


@pytest.mark.parametrize("depth", [1, 3])
def test_endpoints_and_moments_do_not_affect_predictions(depth: int) -> None:
    model, off, on, moments = _problem(depth)
    with torch.no_grad():
        expected = [model._icl_predictions_repr_cache(x, 6) for x in (off, on)]
    result, diag = intervene(model, off, on, 6, moments, lambda x: x)
    other, changed = intervene(model, off, on, 6, -moments, lambda x: x)
    for arm in ARMS:
        assert torch.equal(result[arm], other[arm])
    assert torch.equal(diag["mass"], -changed["mass"])
    assert torch.equal(expected[0], result["off"]) and torch.equal(expected[1], result["on"])
    assert (diag["tv"] >= 0).all() and (diag["tv"] <= 1).all()
    assert diag["tv"].max() > 0
    if depth == 1:
        for left, right in (("take_a", "a"), ("block_a", "vr"), ("take_v", "v"), ("block_v", "ar")):
            torch.testing.assert_close(result[left], result[right], rtol=2.e-6, atol=2.e-6)


def test_one_layer_against_manual_switches() -> None:
    model, off, on, moments = _problem()
    results, _ = intervene(model, off, on, 6, moments, lambda x: x)
    block = model.tf_icl.blocks[0]
    weights = block.attn.in_proj_weight.chunk(3)
    bias = block.attn.in_proj_bias.chunk(3)
    for i, arm in enumerate(DIRECT):
        x = on if i & 4 else off
        attn_input = block.norm1(on if i & 1 else off)
        value_input = block.norm1(on if i & 2 else off)
        tensors = [attn_input, attn_input[:, :6], value_input[:, :6]]
        q, k, v = [torch.nn.functional.linear(t, w, b).reshape(1, -1, 2, 8).transpose(1, 2)
                   for t, w, b in zip(tensors, weights, bias, strict=True)]
        a = ((q @ k.transpose(2, 3)) / 8**.5).softmax(-1)
        x = x + block.attn.out_proj((a @ v).transpose(1, 2).reshape(1, 11, 16))
        x = x + block._ff_block(block.norm2(x))
        expected = model.decoder(model.ln(x))
        torch.testing.assert_close(results[arm], expected, rtol=2.e-6, atol=2.e-6)


def test_shapley_interaction_allocation() -> None:
    x = dict.fromkeys(ARMS, 0.)
    x.update(a=1., av=3., ar=1., on=6.)
    result = _effects(x)
    np.testing.assert_allclose([result["phi_a"], result["phi_v"], result["phi_r"]], [3., 2., 1.])
