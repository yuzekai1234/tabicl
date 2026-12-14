"""Reliability of a pooled reader when its constituents disagree.

Used by study_rars_disagreement_budget.py. The receiver-side estimate of
dispersion is computed once on the original held-out fits. No variance from
a batch of queries is used to choose an individual mixing weight.
"""

from __future__ import annotations

import numpy as np

import _rars_rei_recipe as recipe
from _rars_reg_reader import Evidence


# ---- Measure how much pre-combination spread remains as actual error
def calibration(
    target: np.ndarray,
    read: Evidence,
    basis: np.ndarray,
    coef: np.ndarray,
) -> dict[str, float]:
    """Regress squared held-out error on the disagreement of the same held-out sources.

    Parameters
    ----------
    target : ndarray
        Selected training labels in their original context order.
    read : Evidence
        Cross-fitted predictions and the unchanged refit for output fusion.
    basis, coef : ndarray
        Training-source estimates and the three maps in receiver-fold order.
        Only the first K rows and the first two maps enter the calculation.
    """
    k = len(target)
    if (target.ndim != 1 or k != len(read.order) or basis.ndim != 2 or len(basis) < k
            or coef.shape != (3, basis.shape[1]) or (coef[:2] < 0.).any()
            or not np.allclose(coef[:2].sum(1), 1., atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Invalid cross-fit coordinates")
    center = read.scores[:k].cpu().numpy()
    delta = np.empty(k, dtype=np.float64)
    for idx, w in zip(np.array_split(read.order.cpu().numpy(), 2), coef[:2], strict=True):
        z = basis[idx]
        np.testing.assert_allclose(z @ w, center[idx], rtol=1.e-8, atol=1.e-9)
        delta[idx] = ((z-center[idx, None])**2) @ w
    err = (center-target)**2
    if not np.isclose(err.mean(), read.risk**2, atol=1.e-26, rtol=2.e-9) or not np.isfinite(delta).all():
        raise ValueError("Calibration error changed")
    r2, b = read.risk**2, float(delta.mean())
    eta = r2/(r2+b) if r2+b else 0.
    excess = min(1., r2/b) if b else 1.
    centered = delta-b
    den = centered @ centered
    if b and den > np.finfo(float).eps*len(delta)*b*b:
        gamma = float(np.clip((centered @ (err-r2))/den, 0., r2/b))
    else:
        gamma = 0.
    return dict(risk2=r2, spread2=b, eta=eta, excess=excess, gamma=gamma)


# ---- Conditioning on an original or written donor gives the same weights for both recipients
def rules(p: np.ndarray, width: np.ndarray, read: Evidence, fit: dict[str, float]) -> dict[str, np.ndarray]:
    """Return one shallow weight per query. Each rule uses one frozen neural output only."""
    if p.shape != read.refit.shape or width.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Unpaired donor predictions")
    r, b = fit["risk2"], fit["spread2"]
    eta, excess, gamma = fit["eta"], fit["excess"], fit["gamma"]
    width2 = np.maximum(width, np.finfo(float).eps*max(read.risk, 1.))**2
    a = .5*(width2+r)*(1.+recipe.WIDTH/len(read.order))**2
    s = read.disagreement**2

    def weight(spread: np.ndarray, risk: np.ndarray) -> np.ndarray:
        return 1./(1.+spread/(4.*width2))/(1.+risk/a)

    harmonic = np.divide(s*r, s+r, out=np.zeros_like(s), where=(s+r) > 0.)
    truncated = np.minimum(s, r)
    result = {
        "locked": recipe.weight(width, read),
        "moment": weight(eta*s, eta*(r+s)),
        "moment_cap": weight(eta*s, r+s),
        "moment_risk": weight(s, eta*(r+s)),
        "anchor": weight(eta*s, r+eta*s),
        "excess": weight(excess*s, r+excess*s),
        "slope": weight(gamma*s, np.maximum(r-gamma*b, 0.)+gamma*s),
        "truncate": weight(truncated, r+truncated),
        "harmonic": weight(harmonic, r+harmonic),
        "none": weight(s*0., r+s*0.),
    }
    correction = 1.-result["locked"]
    amount = np.abs(correction*(p-read.refit))
    ratio = np.divide(read.risk, amount, out=np.ones_like(amount), where=amount > 0.)
    denom = np.hypot(read.risk, amount)
    smooth = np.divide(read.risk, denom, out=np.ones_like(amount), where=denom > 0.)
    result["project"] = 1.-correction*np.minimum(1., ratio)
    result["smooth"] = 1.-correction*smooth
    for name, alpha in result.items():
        if not np.all((alpha >= 0.) & (alpha <= 1.)):
            raise ValueError(("Invalid mixing weight", name))
        if name in ("project", "smooth"):
            limit = read.risk+8.*np.finfo(float).eps*(np.abs(p)+np.abs(read.refit)+1.)
            if np.any(np.abs(recipe.combine(p, alpha, read)-read.refit) > limit):
                raise ValueError("Correction escaped its radius")
    return result
