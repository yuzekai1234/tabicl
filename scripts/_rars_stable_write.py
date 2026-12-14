"""Single-pass variant of the joint inverse using delete-one slope variance.

    from _rars_stable_write import update
    displacement, diagnostic = update(hidden, field, lam=4.)

Use the same centered auxiliary coordinates and fold order as _rars_unified.
Each reference group estimates its own coefficient. There is no supervision
from receiver labels or queries in this mapping.
"""

from __future__ import annotations

from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_press_gate import leave_one_out, strength
from _rars_rei_recipe import SEED, STEP
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Only the evidence-side marginal is needed for the correction
ARMS = ("corrected", "corrected_residual", "corrected_inverse", "skill")


def shrink(x: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Return the ridge slope and the fraction of slope energy left after variance correction.

    Parameters
    ----------
    x, t : Tensor
        Centered native and evidence matrices with the same reference rows.
        The penalty is fixed when calculating the effect of each deletion.
    """
    if x.ndim != 2 or t.ndim != 2 or len(x) != len(t) or min(*x.shape, t.size(1)) < 1:
        raise ValueError("Two aligned nonempty matrices required")
    n, d = x.shape
    if n == 1:
        return x.new_zeros((d, t.size(1))), x.new_ones(())
    p = _ridge(x, t)
    dual = n < d
    gram = x @ x.T if dual else x.T @ x
    rho = (gram.diagonal().sum()/d).clamp_min(1.e-7)
    gram.diagonal().add_(rho)
    inv, info = torch.linalg.inv_ex(gram)
    if info.item():
        raise ArithmeticError("Singular regularized design")
    v = inv @ x if dual else x @ inv
    lev = 1. - rho*inv.diagonal() if dual else (v*x).sum(1)
    e = (t-x @ p)/(1.-1./n-lev).clamp_min(1.e-6)[:, None]
    # Preserve the arithmetic of the development experiment without constructing the d x d marginal.
    total = v.T @ e
    target = e.T @ (e*v.square().sum(1, keepdim=True)) - (total.T @ total)/n
    covariance = (target+target.T)*(.5*(n-1.)/n)
    noise = covariance.diagonal().sum().clamp_min(0.)
    g = (1.-noise/p.square().sum().clamp_min(1.e-12)).clamp(0., 1.)
    return p, g


# ---- Freeze the relative contributions before computing the full test suite
@torch.no_grad()
def update(
    hidden: Tensor,
    field: EvidenceField,
    lam: float,
    variant: str = "corrected",
) -> tuple[Tensor, Tensor]:
    """Return the displacement and the three coefficients for the two support folds and the query."""
    if (variant not in ARMS or hidden.ndim != 2 or hidden.device != field.scores.device
            or len(hidden) != len(field.scores) or lam <= 0.):
        raise ValueError("Invalid displacement inputs")
    with torch.autocast(hidden.device.type, enabled=False):
        h, t, order = hidden.float(), field.scores.float(), field.order
        k = len(order)
        norm = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
        x = h/norm
        w = walsh(t.size(1), h.size(1), h.device, SEED)
        out, factors = torch.empty_like(h), []
        for ref, dst in [(f, f) for f in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
            mx, mt = x[ref].mean(0), t[ref].mean(0)
            a, b = x[ref]-mx, t[ref]-mt
            if variant == "skill":
                p, deleted = leave_one_out(a, b)
                g = strength(b, deleted, "skill")
            else:
                p, g = shrink(a, b)
            factors.append(g)
            scaled = p*g
            left = p if variant == "corrected_inverse" else scaled
            right = p if variant == "corrected_residual" else scaled
            residual = t[dst]-mt-(x[dst]-mx) @ left
            out[dst] = residual @ _inverse(right, w, lam)
        return out*(STEP*field.confidence*norm), torch.stack(factors)
