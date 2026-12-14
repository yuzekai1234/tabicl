"""A800 development study of uncertainty in the native-to-evidence operator.

    bash scripts/run_rars_functional.sh qvar variance first
    bash scripts/run_rars_unified.sh rvar1 4 4 1 study_rars_reg_functional.py --tag rvar1 --mode variance

Compute both marginals of the delete-one covariance. We condition on the
original evidence, centering and regularization rule. A deletion changes
the intercept and slopes, never a shallow learner or a neural parameter.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_press_gate import strength
from _rars_rei_recipe import SEED, STEP
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Exact slope change for ridge with a free intercept
def deletion(x: Tensor, t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the readout, deleted predictions and native and evidence jackknife marginals.

    Parameters
    ----------
    x, t : Tensor
        Two centered matrices with the same reference rows. A receiver from
        outside this set may be transformed later, never supplied here.
    """
    if x.ndim != 2 or t.ndim != 2 or len(x) != len(t) or min(*x.shape, t.size(1)) < 1:
        raise ValueError("Invalid reference matrices")
    n, d = x.shape
    r = t.size(1)
    if n == 1:
        return x.new_zeros((d, r)), torch.zeros_like(t), x.new_zeros((d, d)), t.new_zeros((r, r))
    p = _ridge(x, t)
    dual = n < d
    gram = x @ x.T if dual else x.T @ x
    rho = (gram.diagonal().sum()/d).clamp_min(1.e-7)
    gram.diagonal().add_(rho)
    inverse = torch.linalg.inv_ex(gram).inverse
    v = inverse @ x if dual else x @ inverse
    leverage = 1. - rho * inverse.diagonal() if dual else (v * x).sum(1)
    denom = (1. - 1./n - leverage).clamp_min(1.e-6)
    error = (t - x @ p)/denom[:, None]
    # D_i = -v_i^T e_i. Its mean is a single matrix product.
    total = v.T @ error
    native = v.T @ (v*error.square().sum(1, keepdim=True)) - (total @ total.T)/n
    target = error.T @ (error*v.square().sum(1, keepdim=True)) - (total.T @ total)/n
    factor = .5*(n-1.)/n
    return p, t-error, (native+native.T)*factor, (target+target.T)*factor


def stable_map(p: Tensor, noise: Tensor) -> Tensor:
    """Solve (H+B)G+G(H+B)=2H in the supported eigenspace, H=P^T P."""
    if p.ndim != 2 or noise.shape != (p.size(1), p.size(1)):
        raise ValueError("Invalid evidence marginal")
    h = p.T.double() @ p.double()
    total = h + noise.double()
    s, q = torch.linalg.eigh(.5*(total+total.T))
    keep = s > s.amax().clamp_min(0.) * (p.size(1) * torch.finfo(p.dtype).eps)
    denom = s[:, None] + s[None, :]
    mask = keep[:, None] & keep[None, :]
    coeff = 2. * (q.T @ h @ q) / denom.masked_fill(~mask, 1.)
    estimate = q @ coeff.masked_fill(~mask, 0.) @ q.T
    return (.5*(estimate+estimate.T)).to(p.dtype)


def cautious_inverse(p: Tensor, native: Tensor, frame: Tensor, lam: float) -> Tensor:
    """Minimize the sum of squared channel lengths and directional uncertainty.

    Parameters
    ----------
    p : Tensor
        Slopes from native rows to evidence.
    native : Tensor
        Native side of the delete-one covariance C.
    frame : Tensor
        Fixed auxiliary frame W, one row per evidence coordinate.
    lam : float
        Both the squared auxiliary scale and the unit converting a
        squared prediction error into a squared auxiliary displacement.
    """
    if lam <= 0. or native.shape != (len(p), len(p)) or p.T.shape != frame.shape:
        raise ValueError("Invalid precision or frame")
    precision = native / lam
    precision.diagonal().add_(1.)
    m = torch.linalg.solve_ex(precision, p).result
    gram = p.T @ m
    gram.diagonal().add_(lam)
    return torch.linalg.solve_ex(gram, m.T + sqrt(lam)*frame).result


# ---- Compare the readable amount and the direction used to write the remaining discrepancy
def _maps(p: Tensor, noise: Tensor) -> Iterator[tuple[str, Tensor]]:
    h = p.square().sum()
    b = noise.diagonal().sum().clamp_min(0.)
    yield "trace", p*(h/(h+b).clamp_min(1.e-12))
    yield "corrected", p*(1.-b/h.clamp_min(1.e-12)).clamp(0., 1.)
    yield "matrix", p @ stable_map(p, noise)


def _fold(x: Tensor, t: Tensor, y: Tensor, dest: Tensor, w: Tensor, lam: float) -> Iterator[tuple[str, Tensor]]:
    p, deleted, c, b = deletion(x, t)
    s = strength(t, deleted, "skill")
    original = _inverse(p, w, lam)
    readable = y @ p
    residual, moderated = dest-readable, dest-y @ (p*s)
    yield "skill", moderated @ _inverse(p*s, w, lam)
    yield "skill_residual", moderated @ original
    active = cautious_inverse(p, c, w, lam)
    isotropic = torch.eye(len(p), dtype=p.dtype, device=p.device)*c.diagonal().mean()
    uniform = cautious_inverse(p, isotropic, w, lam)
    for name, mapped in (("precision", active), ("uniform", uniform)):
        yield name, residual @ mapped
        yield name+"_skill", moderated @ mapped
    for name, a in _maps(p, b):
        adapted = _inverse(a, w, lam)
        filtered = dest-y @ a
        yield name, filtered @ adapted
        yield name+"_residual", filtered @ original
        yield name+"_inverse", residual @ adapted
        yield name+"_skill", moderated @ adapted


@torch.no_grad()
def candidates(hidden: Tensor, field: EvidenceField, lam: float) -> Iterator[tuple[str, Tensor]]:
    """Construct all one-pass options without using receiver labels or query statistics."""
    t, h, order = field.scores.float(), hidden.float(), field.order
    if len(t) != len(h) or h.ndim != 2 or h.device != t.device or lam <= 0.:
        raise ValueError("Incompatible inputs")
    k = len(order)
    radius = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
    x = h/radius
    w = walsh(t.size(1), h.size(1), h.device, SEED)
    results = {}
    for ref, dst in [(f, f) for f in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        mx, mt = x[ref].mean(0), t[ref].mean(0)
        for key, step in _fold(x[ref]-mx, t[ref]-mt, x[dst]-mx, t[dst]-mt, w, lam):
            if key not in results:
                results[key] = torch.empty_like(h)
            results[key][dst] = step
    scale = STEP*field.confidence*radius
    for key, step in results.items():
        yield key, step*scale
