"""Select a scalar on an evidence path by the alignment of off-diagonal row pairs.

    bash scripts/run_rars_functional.sh qalign alignment first
    bash scripts/run_rars_unified.sh ralign1 4 2 1 study_rars_reg_functional.py --tag ralign1 --mode alignment

Training-panel indicator only. No attention hooks, neural weight updates
or query-side parameter estimation. Use _rars_partial_reads for references.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import numpy as np
from numpy.polynomial import polynomial as poly
import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei_recipe import SEED, STEP, update
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Polynomial coefficients of the kernel alignment on X+aD
TUNED = ("scale", "attenuate", "ordinary", "shuffle", "blend", "blend_shuffle")
FIXED = ("old", "double", "frame", "halfway")
COLUMNS = ("coefficient", "zero", "one", "upper", "chosen")


def _squared(values: list[Tensor]) -> Tensor:
    # For a matrix-valued polynomial B(a), return coefficients of ||B(a)||^2.
    v = torch.stack([x.flatten() for x in values])
    m = v @ v.T
    if len(values) == 2:
        return torch.stack((m[0, 0], 2.*m[0, 1], m[1, 1]))
    return torch.stack((m[0, 0], 2.*m[0, 1], m[1, 1]+2.*m[0, 2], 2.*m[1, 2], m[2, 2]))


def polynomials(x: Tensor, d: Tensor, y: Tensor, hollow: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    """Compute <K(a),L>, ||K(a)||^2 and ||L||^2 without quadratic storage in row count.

    Parameters
    ----------
    x, d, y : Tensor
        Baseline row geometry, direction and target map. Each has one row
        per reference. No query participates in these inner products.
    hollow : bool
        Apply the orthogonal projection to zero-diagonal, zero-row-sum
        symmetric matrices. Otherwise use ordinary centered alignment.
    """
    if x.ndim != 2 or x.shape != d.shape or y.ndim != 2 or len(y) != len(x) or len(x) < 4:
        raise ValueError("Expected at least four paired rows")
    n = len(x)
    x, d, y = (a.double()-a.double().mean(0) for a in (x, d, y))
    overlap = x.T @ d
    p = _squared([x.T @ y, d.T @ y])
    q = _squared([x.T @ x, overlap+overlap.T, d.T @ d])
    r = (y.T @ y).square().sum()
    if hollow:
        a = torch.stack((x.square().sum(1), 2.*(x*d).sum(1), d.square().sum(1)))
        b = y.square().sum(1)
        first, second = n/(n-2), 1./((n-1)*(n-2))
        p = p - first*(a @ b) + second*a.sum(1)*b.sum()
        q = q - first*_squared(list(a)) + second*_squared(list(a.sum(1)))
        r = r - first*b.square().sum() + second*b.sum().square()
    return p, q, r


def maximize(p: np.ndarray, q: np.ndarray, r: float, upper: float) -> tuple[float, ...]:
    """Evaluate all stationary points and both endpoints. Break numerical ties toward the original."""
    if p.shape != (3,) or q.shape != (5,) or upper < 1. or not np.isfinite(np.r_[p, q, r]).all():
        raise ValueError("Invalid alignment polynomial")
    fallback = (1., 0., 0., 0., 0.)
    norm = np.max(np.abs(q))
    if norm < 1.e-18 or r < 1.e-14:
        return fallback
    deriv = poly.polysub(2.*poly.polymul(poly.polyder(p), q), poly.polymul(p, poly.polyder(q)))[:5]
    candidates = [0., upper, 1.]
    if np.max(np.abs(deriv)) > 0.:
        for root in poly.polyroots(deriv):
            if abs(root.imag) < 1.e-8 and 0. <= root.real <= upper:
                candidates.append(float(root.real))
    den = poly.polyval(candidates, q)
    if min(den) < norm*1.e-13:
        return fallback
    values = poly.polyval(candidates, p)/np.sqrt(r*den)
    if np.max(np.abs(values)) > 1.+1.e-6:
        raise ArithmeticError("Nonphysical correlation")
    near = np.flatnonzero(values > values.max()-1.e-10)
    best = min(near, key=lambda j: (abs(candidates[j]-1.), candidates[j]))
    return candidates[best], float(values[0]), float(values[2]), float(values[1]), float(values[best])


def _fit(x: Tensor, d: Tensor, y: Tensor, upper: float, hollow: bool = True) -> tuple[float, ...]:
    if len(x) < 4:
        return 1., 0., 0., 0., 0.
    p, q, r = polynomials(x, d, y, hollow)
    return maximize(p.cpu().numpy(), q.cpu().numpy(), r.item(), upper)


# ---- Same calibrated reference rows as the conditional-readout control
def _fold(x: Tensor, t: Tensor, y: Tensor, frame: Tensor, step: float, lam: float) -> dict[str, tuple[float, ...]]:
    x, t = x-x.mean(0), t-t.mean(0)
    a = _ridge(x, t)
    joint = ((t - x @ a) @ _inverse(a, frame, lam))*step
    pure = (t @ frame)*(step/sqrt(lam))
    gen = torch.Generator(device=x.device).manual_seed(1013)
    perm = y[torch.randperm(len(y), device=x.device, generator=gen)]
    if len(x) < 4:
        return dict.fromkeys(TUNED, (1., 0., 0., 0., 0.))
    p, q, r = polynomials(x, joint, y)
    values = (p.cpu().numpy(), q.cpu().numpy(), r.item())
    return dict(scale=maximize(*values, 2.), attenuate=maximize(*values, 1.),
                ordinary=_fit(x, joint, y, 2., False), shuffle=_fit(x, joint, perm, 2.),
                blend=_fit(x+pure, joint-pure, y, 1.), blend_shuffle=_fit(x+pure, joint-pure, perm, 1.))


@torch.no_grad()
def candidates(
    hidden: Tensor,
    field: EvidenceField,
    targets: Tensor,
    references: list[Tensor],
    lam: float,
    record: list[Tensor],
) -> Iterator[tuple[str, Tensor]]:
    """Use the fit-fold objective to choose a scalar for the original receiving-fold update.

    Parameters
    ----------
    targets : Tensor
        True label coordinates of real supports, indexed as in the context.
    references : list of Tensor
        Calibrated measurements from _rars_partial_reads. These are the other
        half for each support destination, then all ordered supports for queries.
    record : list of Tensor
        Trace of the chosen coefficient, endpoints and objective, kept off device.
    """
    k = len(field.order)
    if len(references) != 3 or len(targets) != k or targets.ndim != 2 or len(hidden) != len(field.scores):
        raise ValueError("Invalid alignment reference")
    first, second = field.order.tensor_split(2)
    folds = [(second, first), (first, second), (field.order, slice(k, None))]
    with torch.autocast(hidden.device.type, enabled=False):
        joint = update(hidden, field, lam=lam)
        frame = update(hidden, field, "isometric", lam=lam)
        h = hidden.float()
        x = h / (h[:k].norm().clamp_min(1.e-6)/sqrt(k))
        w = walsh(field.scores.size(1), h.size(1), h.device, SEED)
        outputs = {key: torch.empty_like(h) for key in TUNED}
        history = []
        for (ref, dst), fit in zip(folds, references, strict=True):
            if fit.shape != (len(ref), field.scores.size(1)):
                raise ValueError("Missing calibration replay")
            stats = _fold(x[ref], fit.float(), targets[ref].float(), w, STEP*field.confidence, lam)
            history.append([stats[name] for name in TUNED])
            for key in TUNED:
                t = stats[key][0]
                if t == 1.:
                    value = joint[dst]
                elif key.startswith("blend"):
                    value = frame[dst]+t*(joint[dst]-frame[dst])
                else:
                    value = t*joint[dst]
                outputs[key][dst] = value
    record.append(torch.tensor(history, dtype=torch.float64))
    yield "old", joint
    yield "double", 2.*joint
    yield "frame", frame
    yield "halfway", .5*(joint+frame)
    yield from outputs.items()
