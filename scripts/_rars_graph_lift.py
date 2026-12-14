"""Training-only test of the joint Gram matrix before and after folding.

    bash scripts/run_rars_functional.sh qlift graph_lift first
    bash scripts/run_rars_unified.sh rlift1 4 4 1 study_rars_reg_functional.py --tag rlift1 --mode graph_lift

Work with a basis for the graph of the native readout and its orthogonal
complement. The sum of the two component kernels exactly equals the kernel
of the augmented row before folding, within a common choice of reference.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_gram_control import quiet
from _rars_press_gate import leave_one_out, strength
from _rars_rei_recipe import SEED, STEP
from _rars_unified import EvidenceField, _inverse


# ---- Factorization without a square root the size of the native representation
def decompose(x: Tensor, t: Tensor, p: Tensor, theta: float) -> tuple[Tensor, Tensor, Tensor]:
    """Return the readable stretch, innovation along native axes and remaining coordinates.

    Parameters
    ----------
    x : Tensor
        Centered native rows, shape (n, d).
    t : Tensor
        Paired centered evidence, shape (n, b).
    p : Tensor
        Coefficients estimated on the common reference, shape (d, b).
    theta : float
        Amplitude of the appended evidence before changing coordinates.
    """
    if p.shape != (x.size(1), t.size(1)) or len(t) != len(x) or theta < 0.:
        raise ValueError("Inconsistent graph or scale")
    u = theta*p
    gram = u.T @ u
    values, vectors = torch.linalg.eigh(.5*(gram+gram.T))
    root = (1.+values.clamp_min(0.)).sqrt()
    projected = x @ u
    z = (((theta*t-projected) @ vectors) / root) @ vectors.T
    stretch = (((projected @ vectors) / (1.+root)) @ vectors.T) @ u.T
    return stretch, z @ u.T, z


def _align(new: Tensor, old: Tensor) -> Tensor:
    # Align each row separately. No pooling over queries. Fall back to the old
    # vector on a numerically zero new direction rather than dividing by zero.
    n = new.norm(dim=1, keepdim=True)
    return torch.where(n > 1.e-10, new*(old.norm(dim=1, keepdim=True)/n.clamp_min(1.e-10)), old)


def _variants(
    x: Tensor, t: Tensor, dest: Tensor, target: Tensor, w: Tensor, q: Tensor, lam: float, level: float,
) -> Iterator[tuple[str, Tensor]]:
    p, deleted = leave_one_out(x, t)
    skill = strength(t, deleted, "skill")
    norm = sqrt(lam)
    original = level * ((target - dest @ p) @ _inverse(p, w, lam))
    yield "flat", (target * (level/norm)) @ w
    for name, theta, step in (("lift", level/norm, 1.), ("outer", 1./norm, level)):
        stretch, native, z = decompose(dest, target, p, theta)
        extra = z @ w
        joint = step*(stretch+native+extra)
        yield name, joint
        yield name+"_inverse", step*(native+extra)
        yield name+"_quiet", step*(stretch+native+z @ q)
        if name == "lift":
            yield name+"_matched", _align(joint, original)
            yield name+"_native", stretch+native
            yield name+"_new", extra
            yield name+"_stretch", stretch
        stretch, native, z = decompose(dest, target, p*skill, theta)
        yield name+"_skill", step*(stretch+native+z @ w)


# ---- All comparisons retain the same raw support, evidence and output scores
@torch.no_grad()
def candidates(h: Tensor, field: EvidenceField, lam: float) -> Iterator[tuple[str, Tensor]]:
    """Compute all displacements without labels or test-batch distribution statistics."""
    k, d = len(field.order), h.size(1)
    h, t = h.float(), field.scores.float()
    if len(t) != len(h) or t.size(1) >= d or lam <= 0.:
        raise ValueError("Expected a tall readout and a positive scale")
    radius = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
    x = h/radius
    w = walsh(t.size(1), d, h.device, SEED)
    q = quiet(x[:k], w)
    level = STEP*field.confidence
    results = {}
    for ref, dst in [(g, g) for g in field.order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        mu, nu = x[ref].mean(0), t[ref].mean(0)
        parts = _variants(x[ref]-mu, t[ref]-nu, x[dst]-mu, t[dst]-nu, w, q, lam, level)
        for name, value in parts:
            if name not in results:
                results[name] = torch.empty_like(h)
            results[name][dst] = value
    for name, value in results.items():
        yield name, value*radius
