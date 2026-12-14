"""Numerical invariants for extra RARS delivery paths on A800.

    python -m pytest -q tests/test_rars_relations.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("catboost")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Protocol requires A800")

from _rars_domain_fit import invariant
from _rars_value_fit import pooled
from _rars_value_write import Head
from audit_rars_append import INPUT, features, geometry
from study_rars_relations import frame


# ---- Cross-fitted calibration
def _case(c: int) -> tuple:
    gen = torch.Generator(device="cuda").manual_seed(370)
    k = 119
    y, u = torch.arange(k, device="cuda") % c, torch.arange(k*3, device="cuda") % c
    order = torch.randperm(k, device="cuda", generator=gen)
    groups = [[torch.randn(n, c, width, generator=gen, device="cuda") for width in (6, 3, 1)] for n in (k+17, k*3, 17)]
    return y, u, order, *groups


@pytest.mark.parametrize("treatment", ["balanced", "conditional", "unbalanced", "center", "extrapolate"])
def test_receiver_and_query_independence(treatment):
    y, u, order, a, b, n = _case(3)
    original = invariant(y, u, order, a, b, n, treatment=treatment)
    changed = y.clone()
    first = order.tensor_split(2)[0]
    changed[first] = (changed[first] + 1) % 3
    counter = invariant(changed, u, order, a, b, n, treatment=treatment)
    assert torch.equal(original.logits[first], counter.logits[first])
    assert torch.equal(original.parts[first], counter.parts[first])
    assert not torch.equal(original.logits[len(y):], counter.logits[len(y):])
    for field in [*n, *a]:
        field[-7:] += 3. * torch.randn_like(field[-7:])
    other = invariant(y, u, order, a, b, n, treatment=treatment)
    assert torch.equal(original.logits[:-7], other.logits[:-7])
    assert torch.equal(original.parts[:-7], other.parts[:-7])


def test_zero_constraint_reduces_to_pooled():
    args = _case(5)
    original = pooled(*args)
    value = invariant(*args, strength=0.)
    assert torch.allclose(original.logits, value.logits, rtol=1.e-4, atol=1.e-4)
    assert torch.allclose(original.parts, value.parts, rtol=1.e-4, atol=1.e-4)


# ---- Geometry and additional feature normalization
def test_input_width_and_no_transductive_centering():
    y, _, order, a, *_ = _case(4)
    p, m = a[0][:, :, 0].softmax(1), a[0]
    info = SimpleNamespace(c=4, spec=SimpleNamespace(group_size=3))
    h = Head(info, torch.tensor([1, 0, 3, 2], device=y.device), None, None)
    original = features(h, p, m, order)
    assert tuple(original) == INPUT
    assert original["posterior"].shape == (len(p), 3)
    assert original["triple"].shape == (len(p), 3, 3)
    assert original["all_fields"].shape == (len(p), 9, 3)
    p[-3:] = p[-3:].roll(1, dims=1)
    m[-3:] *= 3.
    other = features(h, p, m, order)
    for field in INPUT:
        assert torch.equal(original[field][:-3], other[field][:-3])


def test_joint_and_incoherent_changes():
    y, _, order, *_ = _case(3)
    gen = torch.Generator(device=y.device).manual_seed(11)
    a, b = torch.randn((2, len(y)+17, 42), generator=gen, device=y.device)
    by = dict(geometry(a, b, order, 17))
    v = by["proposed"].double()
    ref = v[:len(y)] @ v[len(y):].T
    for name, value in by.items():
        w = value.double()
        assert torch.allclose(w.norm(dim=1), v.norm(dim=1), atol=1.e-12)
        block = w[:len(y)] @ w[len(y):].T
        if name in ("joint_perm", "proposed"):
            assert torch.allclose(block, ref, atol=1.e-10)
        else:
            assert not torch.allclose(block, ref, atol=1.e-10)
    u = by["support_sign"].double()
    assert torch.allclose(u[:len(y)] @ u[len(y):].T, -ref)


def test_small_frame_is_an_isometry():
    m = frame(31, 64, torch.device("cuda"), 37)
    assert torch.allclose(m @ m.T, torch.eye(len(m), device=m.device), atol=2.e-6)
